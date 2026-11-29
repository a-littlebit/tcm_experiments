# 待办简报（2026-11-29）——上下文压缩后的恢复入口

> **先读这份，再按需读** `ISSUE_REGISTER_2026-11-29.md` 的 A8 / A13 / A14 / A15。
> 那份是完整登记册（15 条，含历史与证据）；这份只留"要做什么、定了什么、从哪下手"。

## 0. 当前状态（动手前先核对）

| 项 | 值 |
|---|---|
| `tcm_experiments` 分支 | `release/prelim`（初赛态，23 证型 / 102 原子） |
| 开发分支 | `feat/formula-fit-labels`（26 证型 + 国标数据，决赛用） |
| 问题登记册 | 两个分支各一份，**主维护在 `feat`**，改完同步到 `release/prelim` |
| 发布包 | `dist/bundle-2026.11.29.3`，**9 个文件**（8 knowledge + corpus），无 `index` |
| 后端 artifacts | `vectors.npy` + `vectors.manifest.json` + `formulas.jsonl`（语料已发布到这里） |
| 后端测试 | 322 passed / 20 skipped（跑全量前先 `mv .env .env.bak`） |
| 后端最近提交 | `4700845`（废索引）→ `76d0202`（snapshot 容缺）→ `2188cf4`（文档同步） |
| `.cache` 重建 | 只能 conda `py310`（`D:/workspace/env/miniconda3/envs/py310/python.exe`）+ `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`，18 秒，产出与原件字节一致 |

## 1. 四项待办

### 顺序：A14 → A13 → A8（A15 独立，可最后）

理由：A14 退役 fusion 后，A13 里"库外表述是否喂给古籍判定"这条纠缠自动消失；
A8 的严格名称匹配需要 A13 的库外工具兜底，否则库外表述无路可走。

---

### A14 典籍链路拆成「检索」与「选择」两步

**问题**：`recommend_formulas` 一次干四件事；检索吃 `state.text`（单轮原型遗留，长对话稀释）；
独立 LLM 判定不复用缓存；`search_ancient` 绑在 `FORMULATED` 帮不上选方。

**已定决策**：

| 工具 | 职责 | 阶段 |
|---|---|---|
| `recommend_formulas` | 只出指方 + 安全校验；返回里附「如需典籍参考可调 `search_ancient`」 | `diagnosed` |
| `search_ancient(query, top_k=8)` | 只做相似检索，删 LLM 判定；返回 name/function/composition_raw/usage/source | `diagnosed`（从 formulated 挪上来） |
| `recommend_ancient(names[], note)` | 记模型选中的方 → 落 state → 前端展示 + 返回详情 | `diagnosed` / `formulated` |

- 防幻觉：`names` 必须来自**本会话** `search_ancient` 返回过的全部结果（累积集合，允许分批检索）
- 幂等覆盖，上限 5 首
- `searched_names` 放 **`InferenceState`**（`AncientEvidence` 每次检索被整体替换，会丢）
- **删 `atom_quotes()`**，`llm/fusion.py` 退役，`session.py` 的 `Verdict` 注册一并删
- 字段诚实：语料只有 `composition_raw` + `usage`，**没有结构化剂量**，不得命名 `dose`

**文档/测试同步**：`docs/api.md`（删 `verdicts`/`relevance`/`direction`，加 `selected`/`top_k`）、前端「典籍参考」区

---

### A13 库外表述去掉伪原子

**问题**：`L1-X-OTHER` 不在知识表，却被当 `evidence` 的 key，导致四处特判
（`view.py:165`、`active_ids()`、打分/symptom_hits、`mention_texts()`）。

**已定决策**：

- `InferenceState.other_mentions: tuple[Mention, ...]` 替代 `evidence["L1-X-OTHER"].mentions`
- 新工具 `record_other_mention(text)` → **返回 `mention_id`**；配 `forget_other_mention(mention_id)`
- **不要 `source` 字段**（它记录的就是患者原本的描述）
- **不做「是否真的说过」的校验**——那需要程序分析自然语言，agent 模式就失去意义
- 删 `PSEUDO_ATOM_ID` / `Evidence.mentions` / `is_pseudo`，去掉四处特判
- **旧会话不兼容**（都是测试数据，关键结论已留档），不需要 deprecated 字段

**前端口径**：标注为**「原文摘录」而不是「患者原话」**（可能混进 agent 转述）；
展示位置（证据页签内单列 vs 独立区块）待定，与前端一起定。

**文档/测试同步**：`docs/api.md`、`test_evidence_ledger.py` 的伪原子测试改为「库外表述不进 hits」

---

### A8 只认精确原子名

**问题**：`resolve_atom` 第三步用 `term_index` 兜底取 `bucket[0][0]`。26 个多指词里，
`形寒肢冷`（同权重）会静默只录「手足不温」，丢掉「畏寒」，且**无任何提示**。

**已定决策**：

- `resolve_atom` 只认 id 与**精确原子名**（两版都零重名：102/102、112/112）
- `add_symptoms` 的 `name` 不匹配 → `ToolError("unknown_atom")`，`allowed_next` 引导先 `recall_atoms`
- `remove_symptom` **同样只认精确名**，**复用 `unknown_atom`** 错误码
- 报错文案**不做**「你是不是想写 X」的模糊提示
- 库外表述走 A13 的新工具，不再靠"解析失败"隐式落库
- 删 `term_index` 全链（唯一消费方就是 `evidence.py:60`）

**别弄错的三件事**：

| 对象 | 状态 |
|---|---|
| L1 原子的 `colloquial` 字段 | **保留**（`shortlist._lex_parts` 用它做 BM25 词面扩展） |
| `symptom_patterns.json` | **保留**（`shortlist._modifier_names` 用它取修饰原子常驻） |
| `colloquial_expansions.json` | 变死，但**暂不处置**（36KB，可脚本重放，不急） |

**总共有三个死文件**（36KB）：`colloquial_expansions` / `syndrome_function_map` / `treatment_lexemes`。
后两个的 `function_map()` / `treatment_lexemes()` 零调用，`anchors`/`manifestations`/`exclude` 零读者。

---

### A15 症状禁忌改为原子级触发（独立，可最后）

**问题**：24 条规则只有 4 条带 `l1_ids`，其余靠 `blob = 既往史 + state.text` 子串匹配。
「我没有麻黄过敏」与「我对麻黄过敏」在子串层面完全一样。

**已定决策**：只认「Agent 已录入的原子 + 结构化档案字段」，**不读任何文本**。

| 类型 | 条数 | 改法 |
|---|---|---|
| `symptom` | 9 | 只认 `active_atoms`，删 `normalized` 子串回落 |
| `syndrome` | 6 | 只认 `syndrome_id`，删对证型名的子串 |
| `history` | 6 | 只读 `profile.past_history`，**绝不拼 `state.text`** |
| `demographic` | 3 | 已是档案字段判断，不动 |

**要补的工作**：20 条缺 `l1_ids` 的规则补成原子级；无法原子化的（如「胃病」）映射到
`past_history` 关键字段。命中结果建议同时写审计事件。

---

## 2. 需要探索的仓库（这一轮还没看过）

| 仓库 | 要确认什么 |
|---|---|
| `tcm_frontend` | 证据面板结构（在哪加「原文摘录」/「患者否认」）；典籍展示位置与字段；`/catalog` 原子列表是否写死数量；capabilities 文案 |
| `tcm_backend/client`（舌象客户端） | 复用前端 dist，前端改动是否要重新构建分发；`capabilities` 是否需要跟着改 |
| `tcm_backend/tongue` | 只出 `tongue_atoms.v1` payload，**大概率不受影响**，确认即可 |
| `tcm_backend/inference` | 上面四项的落点；`tools/` 现有 9 个工具的注册方式；`STAGE_TOOLS` 改法 |

## 3. brainstorming 要产出

1. **spec**：四项的工具契约、state 字段、前端接口变更（含 `api.md` 差异）
2. **plan**：按 A14 → A13 → A8 → A15 分步，每步先写失败测试
3. **验收清单**：每项的逻辑断言（阶段门控、错误信封、状态不变量），**不对比指标**

## 4. 约束（必须遵守）

1. **不在正式项目里做实验**；测试只验逻辑正确（阶段门控、写入语义、错误信封、安全拦截），
   **不跑 top1 / AUROC / 召回率**。要做效果对比，把实现搬到 `tcm_experiments`。
2. 代码不替模型做自然语言判断：不分句、不识别否定、不拼 query。
3. 跑全量前 `mv .env .env.bak`（否则 `test_missing_jwt_secret_is_rejected` 失败）。
4. 删数据结构时**连文档一起扫**（`grep <字段名> docs/` 三十秒的事）——A9 那次教训。
5. 文档跨分支：登记册与简报在 `feat` 主维护，改完 `git checkout feat -- <file>` 同步到 `release/prelim`。
