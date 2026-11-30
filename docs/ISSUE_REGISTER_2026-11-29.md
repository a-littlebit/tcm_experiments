# 问题登记册（截至 2026-11-29 01:30）

> 用途：把「正式比赛项目」和「旧原型」两边的已确认问题集中到一处，避免再靠回忆。
> 每条都带证据（文件:行 / commit / 对话时间戳），可直接复核。
>
> 状态图例：`未修` / `已修` / `待定`（需要决策）/ `不修`（明确接受）
>
> 相关文件：`docs/INFERENCE_PROJECT_SYNC_BACKLOG.md`（正式项目同步待办，2026-11-26）、
> `docs/LIMITATIONS_AND_ROADMAP.md`（方法固有局限）、`docs/MEETING_BRIEF_2026-11-22.md`（答辩口径）、
> **`../tcm_backend/inference/docs/agent-feedback-2026-11-24.md`（Agent 自评 12 条，独立视角）**

---

## A. 正式比赛项目（`tcm_backend/inference`）

### A1 线上流程依赖离线建库产物 bundle　`部分已修`　架构级

**现象**：`tcm_api/container.py:52` 生产装配 `AncientRetriever(load_bundle(core.bundle_dir), ...)`。
知识走 Neo4j（正确），古籍走 bundle（错误）。设计意图是 bundle 只作 `bootstrap` 的输入。

**证据**：`bundle.REQUIRED` 共 10 个文件，线上真正读的只有 3 个——
`manifest.json`、`index/ancient_index.json`、`corpus/corpus.jsonl`；
其余 7 个 knowledge 文件只在离线导入时使用，但 `load_bundle()` 会校验全部 10 个，
所以运行时对整包是硬依赖。

**牵连**：`artifacts/vectors.manifest.json` 只有 `bundle_version / corpus_sha256 / model / dim /
count / dtype / normalize`，**没有 formula_id 映射**。语义路靠「向量行序 ↔ corpus 行序」对应，
因此不去掉这个对应关系，`corpus.jsonl` 就删不掉。

**2026-11-29 已做**（backend `4700845`）：

1. **废弃 `index/ancient_index.json`**——证型级粗排先验阈值未校准（S-09 抽检 95/100 被标
   强映射），与指南指方重复，且是最难自查的一块。发布包 10 → 9 文件，古籍只剩语义召回。
2. **语料移出在线读取路径**——`bootstrap` 把 `corpus.jsonl` 发布成 `artifacts/formulas.jsonl`，
   在线只读产物目录；发布包退化为纯离线输入。
3. 向量同源校验改以 `corpus_sha256` 为准，重新打包不再让向量失效。

**仍剩两步**：

| 步骤 | 说明 |
|---|---|
| 去 `load_bundle()` | `container.py:52` 仍为 `AncientRetriever` 构造传 bundle；现在只需要 `artifact_dir` 与版本号来源（图里的 `TCM_Meta`） |
| Neo4j 只留指方 | `etl/snapshot.py:110` 仍把 corpus 里 20,989 首全建成 `TCM_Formula` 节点；只导指方后图显著变小，语义命中详情从 `formulas.jsonl` 取 |

> 更远一步的方向（知识层存 SQLite、支持在线编辑）见 **§G**。

---

### A2 诊断状态注入位置不利于前缀缓存　`已修`（`f3a3655`）

**现象**：`src/tcm_agent/graph.py` 的 `agent_node` 组装 prompt：

```python
prompt = [SystemMessage(SYSTEM_PROMPT),
          SystemMessage(render_context(state["inference"], deps))]
reply = call_model(model, prompt + list(state["messages"]), ...)
```

**已满足的部分**：`render_context` 是**每次模型调用前**重算的，不是在启动一轮时算一次
（`session._payload()` 只追加 `HumanMessage`，不注入上下文）。

**未满足的部分**：它排在第 2 位，每次调用都变，于是从第 2 个 token 起前缀分叉，
glm / 千帆的 prefix cache 全部失效。

**处置**：已移到 `state["messages"]` 之后，并加测试 `test_context_sits_at_tail_for_prefix_cache`
锁住新契约（首条角色提示、末条快照、全程只有两条 system）。
**未验证**：提供方是否接受末尾的 system 消息（OpenAI 兼容端点通常允许，需真机试一次）。

---

### A3 病历主诉直接取第一句话　`已修`（`f3a3655`）

**现象**：`src/tcm_agent/tools/emr.py:152` → `chief_complaint=_first_user_text(state)[:60]`，
`_first_user_text`（同文件 :45）取第一条 `human` 消息。

**实测后果**：第一句是「你好」，生成的病历主诉就是「你好」。

**备注**：`generate_emr` 是**确定性拼装、不调模型**的工具，所以它没有能力概括主诉。

**处置**：`chief_complaint` 已做成工具参数；留空时三级回退
（首句须像主诉 → 否则用前两个原子名拼接），寒暄词表挡「你好」这类。

---

### A4 四层词面匹配（含否定检测）已删除　`已修`（`5605d00`）

**处置（2026-11-29）**：删除 `src/tcm_inference/text/matcher.py`（四层匹配 / 否定窗口 / 分句符）
与 `src/tcm_inference/steps/normalize.py`。

连带改动：

- `submit_text` 只留痕、不再抽原子——文本到原子的映射归 Agent（`recall_atoms` + `add_symptoms`）；
- 55 例的文本抽取结果**离线冻结**进 `tests/fixtures/gold_cases.jsonl` 的 `atoms` 字段，
  `run_case` 直接读原子而不是解析文本；验收复测 **top1 51/51、tier 51/52**，与原基线完全一致；
- 召回工具改为按空格/逗号切关键词（分词交给模型），逐词召回取并集。

**仍未接线（不是遗漏，是留待决赛）**：

| 残留 | 说明 |
|---|---|
| `text/shortlist.py` 的 `_clauses` 分句语义 | 检索侧启发式，输入已由模型分好词，基本不触发；保留以免动召回基线 |
| `llm/atoms.py`（`select_atoms`） | 原被 `normalize` 调用，现已无调用者 |
| `repo.pattern_list()`（L4 正则） | matcher 删了，但 `shortlist._modifier_names` 仍用它取「修饰原子常驻」——**该文件仍活**，不能删 |
| `resolve_atom` 走 `term_index` 的 0.95 口语兜底 | 见 A8，含多指风险 |

---

### A5 缺「患者否认」通道　`已修（2026-11-30，commit 区间 b2152b6…f32410a）`　前后端口径已同步

**现象**：`EvidenceStatus` 只有 `active / removed_by_agent / removed_by_doctor`。
`remove` 的语义是「撤回自己录错的」，**不是否认**。Agent 无法表达「患者明确说没有」。

**后果（两个方向）**：

| 方向 | 表现 |
|---|---|
| 体验 | 患者说「别的倒没有」，下一轮仍可能被问同样的项；`asked` 只回溯一轮（见 A12） |
| 临床 | 排除其他证型的依据没留痕，病历里说不出「为何不是脾胃湿热」（Agent 自评 #4） |

**2026-11-29 定的方案：叫 `denied`，不叫 `excluded`。**

理由：系统里 `excluded` 已经指**证型档位**（m/s 不够），再拿它表示「患者否认」必然混淆。
而且本轮方案**只抑制追问，不参与判据**——名字必须诚实。

三条边界：

1. **不参与判据**：`status="denied_by_agent"`、`active=False`，`active_evidence()` 拿不到它，
   打分/出方/古籍全不受影响。
2. **留痕**：存 `raw`（患者原话「没有胃胀」）与 `reason`，审计可回溯。
   这与库外表述（`L1-X-OTHER`）同类：**记录但不参与辨证**。
3. **支持翻供**：否认后又说有，`add_symptoms` 按 key 覆盖 `denied` 即可（`with_evidence` 天然如此）。

**实现清单（四步，都不碰打分）**：

| 步骤 | 改动 | 仓库 |
|---|---|---|
| 状态 | `EvidenceStatus` 加 `denied_by_agent` | inference |
| 工具 | `exclude_symptom(names[], reason)`，写 `source="agent"` | inference |
| 追问过滤 | `_questions_from_candidates` 跳过 `matched_atoms` 全被 denied 的项 | inference |
| 展示 | `render_context` 加「患者否认」行并注明**不参与辨证** | inference |
| 面板 | 证据页签单列「患者否认」区（灰显），与库外表述同口径 | **tcm_frontend** |

**为什么暂缓**：会牵动前端面板的证据分区与文案口径，要和前端一起改，避免口径分叉。
「不参与辨证」这句话必须与库外表述用同一套表述。

**实施结果（2026-11-30）**：

- **状态字段**：`EvidenceStatus` 加 `denied_by_agent`，`Evidence.reason` 留原话与理由；
  `active=False` 自动不进辨证（`b2152b6`）。
- **工具**：新增 `exclude_symptom`，只收库内精确 `atom_id`/`name`，库外名报 `unknown_atom`；
  否认后可被 `add_symptoms` 覆盖（翻供），红旗仍扫原话（`b8b1d4a`、`ae480eb`）。
- **追问过滤**：`_questions_from_candidates` 跳过 `matched_atoms` 全被否认的判据；
  部分否认仍问，问过未答下一轮仍可问（`1c3eab1`）。
- **渲染**：`render_context` 输出「患者否认（不参与辨证）：原子名（原话/理由）」，
  空则不输出，且**不输出「已问过」段**（`6815b5c`）。
- **前端分区**：证据页签在「原文摘录」前加「患者否认」灰显区（复用 `.row.removed`，
  无删除按钮），固定文案「只用于追问避重与留档，不参与辨证。」；
  `EvidenceView` 透出 `reason` 供前端展示（`f32410a`、前端 `33383f9`）。
- **A12**：「已问过（未答）跨轮重问」已单独定为**不修**（话术交 LLM），
  本次未引入 `asked_history`，不改 `asked` 集合来源。
- **验证**：后端全量 449 passed / 5 skipped；`tests/test_repo_parity.py` 18 passed；
  前端 `npm run build` 通过。

### A6 典籍先验标注已退役　`已定（2026-11-29）`

**2026-11-29 状态变化**：古籍离线索引废弃后，这条从「接了但没用」变成「**没有接的地方**」。

标注资产是 `syndrome_formula_fit.json`（首推 31 / 可用 234）。它**从来没进过发布包**——
`bundle` 的 8 份 knowledge 里没有这个文件。唯一的上线路径是：

```
syndrome_formula_fit.json
  → .cache/fit_index.json（每条边 5 字段）
  → build_ancient_index.py 压成单个 strong 布尔
  → index/ancient_index.json 的 candidates
  → snapshot.py 产出 TCM_MATCHES / TCM_CANDIDATE_FOR 边
  → 线上 _mapped() 只取 candidates[:15]，读入 strong 却从不使用
```

每一环都在丢信息，最后一环干脆不读。现在 `index/ancient_index.json` 已废弃（A1），
这条链**整条断掉**：`snapshot.build()` 对新包产出 `matches=0 / candidates=0`（已改，
commit `76d0202`）。

**结论：退役（2026-11-29 定）。** 古籍推荐全部走在线语义检索，不再需要证型级先验。

理由不只是「链路断了」，而是**先验本身与新定位冲突**：

- 古籍定位改为「按患者表述找相似方」，输入是患者原话/关键词，**连证型名都不参与检索**
  （`retrieve()` 里 `del syndrome_name, formula_names, active_atoms`，只吃 `query_text`）；
- 既然检索不看证型，任何「证型 → 方剂」的标注都无处施用；
- 而这份标注是 agent 预标、`confirmed_by` 全 null（B4），门槛也没标对（B3）。

**要接受的后果**：古籍佐证与证型脱钩，同一患者换个说法结果会变；两首同样对证的方，
可能因功效措辞差异排序相差很大。这是「相似推荐」的固有属性，不是缺陷——但要写进答辩口径。

### A6-1 归档清单（文件保留，不再进线）

| 资产 | 处置 |
|---|---|
| `knowledge/syndrome_formula_fit.json`（780 条：首推 31 / 可用 234） | 归档保留，答辩可讲「验证后否掉」 |
| `.cache/fit_index.json` | 不再生成 |
| `etl/build_fit_batch.py` `build_fit_index.py` `build_fit_knowledge.py` `build_fit_review_sheet.py` `build_full_fit_batch.py` `derive_fit_tiers.py` `build_primary_specificity.py` `propose_anchors.py` | 死代码（索引废弃后无调用方） |
| `eval/FIT_STANDARD.md` `eval/fit_full_review_sheet.md` `eval/ancient_relevance*.jsonl` | 历史材料 |
| `TCM_MATCHES` / `TCM_CANDIDATE_FOR` 边 | 已归零（`snapshot.build()` 对新包 matches=0 / candidates=0） |
| `feat/formula-fit-labels` 分支 | **不删**：它还承载国标数据（26 证型），决赛要用 |

后端已无任何消费方：`grep formula_fit\|fit_tier\|fit_index` 在 `src/` `etl/` `scripts/` 全空。

原描述（保留作记录）：

- `_mapped()` 直接遍历 `block["candidates"][:MAPPED_LIMIT]`（15 条），**不看 `strong`、不看档位**；
  `strong` 字段读入后从未使用 → 265 条标注在比赛项目里完全没生效，线上拿的是粗筛排名。
- 同文件 docstring 写「取前 12 条」，常量是 15。

### A7 证据级别最高的推荐被关闭　`待定`　产品级损失

**现象**：`knowledge/syndromes.json` 45 条指方里有 **11 条 `enabled: false`**：

| 证型 | 方剂 | 证据级别 | 推荐强度 |
|---|---|---|---|
| S-03 肝胃不和 | 气滞胃痛颗粒 | **Ⅰ级** | 强推荐 |
| S-03 肝胃不和 | 荜铃胃痛颗粒 | **Ⅰ级** | 强推荐 |
| S-03 肝胃不和 | 枳实总黄酮片 | **Ⅰ级** | 强推荐 |
| S-02 脾虚气滞 | 枳术宽中胶囊 | Ⅱ级 | 强推荐 |
| S-02 脾虚气滞 | 香砂六君丸 | 专家共识 | 强推荐 |
| S-05 脾胃虚寒 | 参苓白术颗粒 | Ⅱ级 | 弱推荐 |
| S-05 脾胃虚寒 | 附子理中丸 | 专家共识 | 弱推荐 |
| S-03 肝胃不和 | 达立通颗粒 | Ⅲ级 | 弱推荐 |
| S-05 | 黄芪建中汤合理中汤 / 黄芪建中汤 | — | — |
| S-06 肝胃郁热 | 化肝煎合左金丸 | — | — |

**前 8 条是中成药，其中 3 条 Ⅰ 级是整个知识库证据级别最高的推荐**（其余方剂最高 Ⅲ 级）；
后 3 条无证据级别，是合方。

**真实原因**（不是立场排斥）：安全校验完全依赖逐味组成——
`agent/safety.py:270` 的十八反 / 十九畏 / 毒性检查都要 `_composition_canon(formula)`，
中成药没有组成数据就跑不了，只能关闭。
README 写的是「中成药推荐（数据已备，输出层关闭）」，说明数据是刻意备好的。

**处置**：需要决策——是补中成药组成（工作量大、也不一定有权威来源），
还是接受「安全规则覆盖不到的方不给」并把这个理由写进答辩口径。
**初赛前不动。**

---

### A8 `resolve_atom` 的宽容兜底应删除　`已修`（`fad5f40` / `fe4952e`）

**现状**（`tools/evidence.py:49`）三步解析：① 合法 id → ② 精确 name → ③ **`term_index` 兜底
取 `bucket[0][0]`**。第三步是问题所在。

实测（23 证型包，`term_index` 808 词条，其中 **26 个多指词**）：

```
形寒肢冷 → L1-S023 手足不温(0.95) / L1-S044 畏寒(0.95)   ← 同权重，取桶里第一个
苔黄厚腻 → 苔黄 / 苔厚 / 苔腻                             ← 三轴，只取其一
口干     → L1-S016 两次                                  ← 同原子，无害
```

修正一处旧描述：不是「取权重最高」，而是**同权重时取桶内第一项**，顺序由建索引时的插入顺序决定。

**两种失败模式的可见度完全不同**：

| 情况 | 结果 | 可观测 |
|---|---|---|
| 写了库里没有的词 | 落库外表述 | 好：面板可见、审计可查 |
| 写了多指词 | 只录一个原子，其余静默丢失 | **坏：无任何提示，看着完全正常** |

后果示例：Agent 写「形寒肢冷」（国标原文用语），系统只录「手足不温」，「畏寒」丢了；
若某证判据要的是「畏寒」，这一项就判不出来，而面板上显示的是一条看起来正确的证据。

**决策（2026-11-29）**：**只认 id 与精确原子名**，其余一律报错。

理由：`recall_atoms` 返回的是原子名，工具描述也要求逐字照抄，而原子名在两版里都唯一
（102 个原子 102 个名，112 个原子 112 个名，零重名）。既然上游已经给了唯一标识，
下游不该再猜。

| # | 改动 |
|---|---|
| 1 | `resolve_atom` 删第三步兜底，只留 id → 精确 name |
| 2 | `add_symptoms` 的 `name` 不匹配 → `ToolError("unknown_atom")`，`allowed_next` 引导先 `recall_atoms` |
| 3 | 库外表述改走独立工具（见 **A13**），不再靠「解析失败」隐式落库 |
| 4 | 报错文案**不做**「你是不是想写 X」的模糊提示——那等于把刚删的宽容换个地方塞回来 |
| 5 | 删 `term_index` 全链：唯一消费方就是这里（`grep term_index()` 只有 evidence.py:60），连带 `build_term_index` 退场 |

**代价**：Agent 写错就多一轮，比静默落库外更费 token；换来「错得看得见」。
可在 trace 里观测 `unknown_atom` 错误率与修正所需的 tool call 数。

**纠正一处**（2026-11-29 复核）：笼统说「口语 0.95 一起退场」是错的。`colloquial` 有两个用途——

| 用途 | 位置 | 删 term_index 后 |
|---|---|---|
| 词 → 原子的精确映射（0.95） | `repository.build_term_index` | 死 |
| BM25 词面扩展 | `shortlist._lex_parts`（`*list(atom["colloquial"])`） | **仍活** |

所以 L1 原子里的 `colloquial` 字段**必须保留**；`symptom_patterns.json` 同理仍活
（`shortlist._modifier_names`）。真正变死的只有独立的 `colloquial_expansions.json`——
它只被 `build_term_index` 读（`memory.py:114`、`neo4j_repo.py:158`）。

**A8 已定（2026-11-29）**：

1. `remove_symptom` **同样只认精确名**，报错复用 `unknown_atom` 错误码。
2. `colloquial_expansions.json` **暂不处置**：删 `term_index` 后它没有消费方，但留在包里无害。
   决赛若优化召回的 BM25 词面，可把这 270 条并入 `shortlist._lex_parts`。
   同类死文件还有 `syndrome_function_map.json`（`function_map()` 零调用，`anchors`/`manifestations`/
   `exclude` 在 `src/` 零读者）与 `treatment_lexemes.json`（零调用，只服务已废弃的索引）。
   **三个加起来只有 36KB**，且都由 `tcm_experiments` 的脚本可从仓库重放，删了不影响可复现性——
   但收益极小，不急于这一轮。
3. L1 原子的 `colloquial` 字段与 `symptom_patterns.json` **必须保留**（前者供 BM25 词面扩展，
   后者供修饰原子常驻）。

### A9 知识层口径三处不同步　`已消失`（2026-11-29）

**原问题**（26 证型时期）：`knowledge/` 是 26 证 / 112 原子，正式项目 bundle 仍 23 证 / 102 原子
（`2026.11.23.1`，`producer.commit=37b305c`），而文档与 `/catalog`、capabilities 都写 23。
根因不是标注错，是国标数据补完后**没有重导 bundle**，派生链
`build_l1 → derive_caps → export_snapshot → build_ancient_index → import_to_neo4j` 被跳过。

**现状：不存在了。** 初赛改用 23 证型，`release/prelim` 停在 `37b305c`，三处自然一致：

| 层 | 实际 |
|---|---|
| `knowledge/`（`release/prelim`） | 23 证型 / 102 原子 |
| 发布包 `2026.11.29.3` | 23 / 102（9 文件） |
| 文档与 `/catalog` / capabilities | 23 / 102 |

**国标数据仍在 `feat/formula-fit-labels`**，决赛若启用，这套同步要重做一遍：
重导 bundle → 同步 `docs/offline.md` 与 `pulse_map.py` 的口径 → 核对前端 `/catalog`。

**但今天引入了另一类不同步，已修**（backend commit `2188cf4`）。索引退场后有三处文档
还在描述旧结构：

| 位置 | 原文 | 已改为 |
|---|---|---|
| `docs/architecture.md:30` | 「古籍索引随包走，语义路只做补位」 | 索引已废弃，古籍只剩语义召回 |
| `docs/offline.md` 包结构图 | 画着 `index/ancient_index.json`（2.6MB） | 改为 9 文件 + 语料发布到 artifacts |
| `docs/offline.md` 导出规则 | 「先校验索引版本戳再打包」 | 不再校验（索引退场，该风险消失） |

教训：删数据结构的改动必须连文档一起扫——`grep ancient_index docs/` 三十秒就能发现。

### A10 `strong` 字段与档位在索引层被压扁　`已修`

`build_ancient_index.py` 曾把「首推 ∪ 可用」压成单个 `strong: true`，
`fit_tier` 在索引和图边上都丢失。
11-26 重写为 `etl/build_fit_index.py`，`TCM_MATCHES` 边只留 5 个字段：
`syndrome_id / formula_id / fit_tier / why / confirmed_by`。
删掉 `rank / sem / lex / comp / auth / evidence / total / reasons / strong` 与边上的方剂属性。

**但正式项目侧的 `snapshot.py` 仍在读旧字段** → 见 `INFERENCE_PROJECT_SYNC_BACKLOG.md` §3。

---

### A12 追问只避连续两轮重复，跨轮会重问　`不修（话术交 LLM，2026-11-30 定）`

**2026-11-30 决定：不修。** 患者没回答可能是问题太多没回过来，此时再问一次合理；
「要不要再问、怎么问」属于对话话术，交给 LLM 判断。系统只记录「已确认」与「已否认」
两类确定性事实（A5 的 `denied_by_agent`），不引入 `asked_history`，不改 `asked` 集合来源。
下方原文保留作历史记录。

**机制（三道）**：

| 机制 | 实现 | 覆盖 |
|---|---|---|
| 已满足项自动消失 | `e.satisfied` 的项不进候选池 | 答过的不会再问 |
| `asked` 集合 | `followup.run` 里 `asked_set.update(prev.questions)` | **只回溯一轮** |
| 上限 5 条 | `MAX_QUESTIONS = 5` | 控制单轮长度 |

**缺口**：`FollowupRequest` 只存**当前轮**的 `questions`（`domain/result.py:91`），没有累积历史。
所以「问了但患者没回答」的项：第 1 轮问 → 第 2 轮被 `asked` 挡住 → 第 3 轮 `prev` 换成第 2 轮的
清单，它又回到缺失池，**再问一遍**。

Agent 路径还有一层：追问文案由模型自己组织，`render_context` 的 `_questions()` 只输出当前轮的
问题，没有「历史问过什么」。模型只能靠 messages 记忆，长会话容易重问。

**修法**：

1. `InferenceState` 加累积字段（如 `asked_history: tuple[str, ...]`），`followup.run` 追加而非覆盖；
2. `render_context` 输出「已问过（未答）」清单，让模型自己避开；
3. A5 的 `denied` 落地后，「问过且被否认」的项从此不再问——两者互补，不能互相替代
   （`denied` 只覆盖患者明确否认的那部分）。

### A13 库外表述用伪原子承载，四处特判　`已修`（`d028e52` / `03f3b2d` / `3d14a72`）

**现状**：`PSEUDO_ATOM_ID = "L1-X-OTHER"` **不在知识表里**（102 个原子没有它），
却被当作 `evidence` 字典的 key，`Mention` 挂在它的 `mentions` 字段下。

代价是每个消费方都要特判「这是不是假原子」：

| 位置 | 特判 |
|---|---|
| `view.py:165` | `if atom_id == PSEUDO_ATOM_ID` 才去取 mentions |
| `domain/state.py` | `active_ids()` 会包含这个不存在的 id |
| 打分 / `symptom_hits` | 必须 `is_pseudo` 跳过，否则被当证据 |
| `mention_texts()` | 单独一条读取路径 |

**另一个事实**：后端**已经**把库外表述放进 API 快照了——
`SessionView.other_mentions`（`view.py:98`）由 `from_state()` 填充。
面板看不到是**前端没渲染**，不是后端缺字段。

**决策（2026-11-29）**：拆掉伪原子。

| # | 改动 | 仓库 |
|---|---|---|
| 1 | `InferenceState` 加 `other_mentions: tuple[Mention, ...]`，替代 `evidence["L1-X-OTHER"].mentions` | inference |
| 2 | `mention_texts()` 改读新字段 | inference |
| 3 | 删 `PSEUDO_ATOM_ID`、`Evidence.mentions`、`is_pseudo`，去掉四处特判 | inference |
| 4 | 新工具 `record_other_mention(text)`：append + 按文本去重 | inference |
| 5 | 工具描述：**只做红旗校验与留档，不参与辨证** | inference |
| 6 | 证据页签渲染 `other_mentions`（后端已返回，加渲染即可） | tcm_frontend |
| 7 | `docs/api.md` 同步（新增字段与工具返回） | inference |

**旧会话不做兼容**（2026-11-29 定）：`var/sessions.db` 里都是测试会话，关键结论已转述留档，
可以直接丢弃。因此 `Evidence.mentions` 不需要保留 deprecated 字段。

**一处语义要一并定**：`tools/formula.py:48` 的 `atom_quotes()` 把 `mention_texts()` 也拼进了
古籍判定的输入——也就是说**库外表述目前会影响古籍推荐的 relevance/direction**。
若坚持「只红旗 + 留档」，这行要断；若保留，工具描述应写成「不参与辨证，会作为古籍相似推荐
的参考文本」。二者选一，不要含糊。

> **注意联动**：A14 会把 `llm/fusion.py` 整个退役，`atom_quotes` 届时只服务判定，也就一起删。
> 所以若 A14 先做，这一条自动消失，无需单独决策。

**A13 已定（2026-11-29）**：

1. `record_other_mention(text)` **返回 `mention_id`**；另配 `forget_other_mention(mention_id)` 支持删除。
2. **不要 `source` 字段**——它记录的就是患者原本的描述。
3. **不做「用户是否真的说过」的校验**。理由：那需要程序分析自然语言对话，agent 模式就失去意义了。
   这条同时是 §F 工作约定第 4 条的具体落地。
4. 前端展示位置仍待定（证据页签内单列 vs 独立区块），随 A13 一起做时定。
5. 前端标注为**「原文摘录」而不是「患者原话」**：不做"是否真说过"的校验，就意味着里面可能混进
   agent 转述，措辞上不能让人误以为是逐字引用。

### A14 典籍链路要拆成「检索」与「选择」两步　`已修`（`c22d148`…`8a73956`）

**现状的四个问题**（2026-11-29 复核）：

| # | 问题 | 证据 |
|---|---|---|
| 1 | `recommend_formulas` 一次干四件事：出指方、安全校验、检索古籍、LLM 判定 | `tools/formula.py:102-108` |
| 2 | 检索输入是 `state.text`——**单轮原型的遗留**，多轮累积的全文；长对话里 embedding 被稀释 | `steps/ancient.py:51` `text = state.text if query_text is None else query_text` |
| 3 | 单独的 LLM 判定既没减少污染，又不复用主对话缓存，每次出方白跑一次调用 | `llm/fusion.py` 独立 prompt |
| 4 | `search_ancient` 绑在 `FORMULATED` 阶段，出方早已完成，**帮不上选方** | `state.py` `STAGE_TOOLS` |

**决策**：

| 工具 | 职责 | 阶段 |
|---|---|---|
| `recommend_formulas` | **只出指方 + 安全校验**，不再自动跑古籍；返回里附一句「如需典籍参考可调 `search_ancient`」 | `diagnosed` |
| `search_ancient(query)` | **只做相似检索**，去掉 LLM 判定；返回候选清单 | `diagnosed`（从 `formulated` 挪上来） |
| `recommend_ancient(names[], note)` | 记录模型选中的方 → 落 state → 前端展示 + 返回详情 | `diagnosed` / `formulated` |

`state.text` 作为检索输入的遗留就此消失：检索 query 改由 agent 自己写，天然短、干净、不累积——
与「分词交给模型」是同一条原则。

**`recommend_ancient` 的三个约束**：

1. **防幻觉**：`names` 必须来自**本会话** `search_ancient` 返回过的全部结果（累积集合，
   不是只最近一次）。不在其中 → `unknown_candidate` + `allowed_next: ["search_ancient"]`。
   累积而非"最近一次"，是为了允许模型分批检索后再统一选择。
2. **幂等覆盖**：重复调用 = 改主意，以最后一次为准，不累加。
3. **上限 5 首**，并带 `note` 说明挑选理由。

**字段命名要诚实**：语料只有 `name / function / composition_raw / usage / source / authority / variants`，
**没有结构化剂量**。剂量埋在 `composition_raw` 里且格式混乱（「2两」「各30克」「1合」「少许」混用），
`usage` 是煎服法。所以返回 `composition_raw` + `usage`，**不得命名为 `dose`**，
并附提示「古籍原文，剂量未校订，不可直接照用」。

**工具返回示例**：

```json
{"ok": true, "summary": "已选 2 首典籍参考",
 "data": {"selected": [{"name": "…", "source": "…", "function": "…",
                        "composition_raw": "…", "usage": "…"}]},
 "note": "典籍方剂为按检索词相似召回的参考，不构成治疗建议；原文剂量未校订，不可直接照用。"}
```

**实现清单**：

| # | 改动 | 仓库 |
|---|---|---|
| 1 | `recommend_formulas` 去掉 `run_ancient` 与 `ancient` 返回字段，附检索提示 | inference |
| 2 | `search_ancient` 阶段挪到 `DIAGNOSED`，返回改 name/function/composition_raw/usage/source | inference |
| 3 | 新增 `recommend_ancient`：校验 + 幂等写入 + 返回详情 | inference |
| 4 | `InferenceState`/`AncientEvidence`：`verdicts` → `selected`；新增 `searched_names`（本会话累积） | inference |
| 5 | 删 `llm/fusion.py`、`steps/ancient.py` 判定段、`quotes` 参数、`session.py` 的 `Verdict` 注册 | inference |
| 6 | 前端加「典籍参考」区（与指方分区，标注「相似推荐，非治疗建议」） | tcm_frontend |
| 7 | `docs/api.md` 同步（删 `verdicts`/`relevance`/`direction`，加 `selected`/`top_k`） | inference |

**要接受的代价**：去掉 LLM 判定后古籍是**纯语义相似**，会出现明显不相关的方；
模型判断成为唯一质量闸门。系统不再为"这些方为什么合适"负责——答辩口径也要相应改为
「相似推荐，非专业判断」。

**A14 已定（2026-11-29）**：

1. `search_ancient` 加 `top_k` 参数（与 `recall_atoms` 一致），**默认 8**。
2. `searched_names` 放 **`InferenceState`**（不放 `AncientEvidence`）：后者每次检索都被整体替换，
   累积会丢；放 state 上不需要额外合并逻辑。
3. **删 `atom_quotes()`**：fusion 退役后它只服务判定，一并删除；
   连带 A13 里「库外表述是否喂给古籍判定」的未定点自动消失。

### A15 症状禁忌的触发有一半靠子串匹配　`已修`（`51c674d` / `5850db2` + 数据 `b51342a`）

**现状**（`safety.py:214` `_triggered`）：

```python
blob = " ".join(profile.conditions) + " " + raw_text

if ttype == "symptom":
    if set(rule.get("l1_ids") or []) & active_atoms:
        return True
    return any(k in blob for k in rule["normalized"])   # ← 回落到子串匹配
if ttype == "history":
    return any(k in blob for k in rule["normalized"])
```

**规则里只有 4 条带 `l1_ids`**（TB-04/05/09/10），共 24 条。也就是说 `symptom` 9 条里多数、
`history` 6 条全部、`syndrome` 6 条（用 `raw_symptoms` 找证型名），**实际靠字符串**。

**为什么要单列**：`blob` 是「既往史 + `state.text` 全部原文」拼接。患者说「我没有麻黄过敏」与
「我对麻黄过敏」在子串层面**完全一样**，都会触发 TB 规则。多轮对话里必然误报。

**这与 §F 第 4 条（代码不替模型做自然语言判断）直接冲突**，而且比 matcher 更隐蔽：
它只在出方时触发，出错了表现为「莫名降档」或「该拦没拦」。

**修法（2026-11-29 定）：只认「Agent 已录入的原子 + 结构化档案字段」，不再看任何文本。**

| 触发类型 | 条数 | 改法 |
|---|---|---|
| `symptom` | 9 | **只认 `active_atoms`**（即 `add_symptoms` 录进来的原子），删掉 `normalized` 子串回落 |
| `syndrome` | 6 | **只认 `syndrome_id`**，删掉 `raw_symptoms` 对证型名的子串 |
| `history` | 6 | **只读 `profile.past_history`** 这个结构化字段，**绝对不拼 `state.text`** |
| `demographic` | 3 | 已经是档案字段判断（哺乳期/妊娠/月经期），保持不动 |

这样整条链上没有一处读患者原文：文本 → 原子由 Agent 负责，禁忌只吃原子与档案。
「我没有麻黄过敏」不会被任何子串命中，因为否定句里不会产出对应的阳性原子。

**要补的工作**：20 条缺 `l1_ids` 的规则要补成原子级触发，缺的原子先在知识层补；
`history` 类里若概念确实无法原子化（如「胃病」），就映射到 `past_history` 的关键字段，
而不是回落到原文匹配。

**顺带**：命中结果目前只拼进 `findings` 文本，建议同时写审计事件，便于回溯误报。

### A16 舌象链路的契约精度与两处小瑕疵　`记档，暂不改`

**2026-11-29 评审结论：四项改动（A8/A13/A14/A15）不需要动舌象客户端或舌象服务一行代码。**

耦合面实测：

| 检查项 | 结果 |
|---|---|
| 通配反代 | 客户端 `/api/v1/{path:path}` 原样转发，新字段与新工具自动透传，客户端不认识 `SessionView` |
| 舌象原子对齐 | 22 个原子，`taxonomy.ATOM_NAME` 与 bundle `l1_symptoms.json` **名称 100% 一致，双向无差集** |
| 被删对象引用 | 两个仓库都不知 `ancient_index` / `state.v1` / 包内文件数 / 工具清单 |
| 测试 | client 25 passed；tongue 5 passed / 6 skipped（权重与样例图依赖） |
| 真机 | `/tongue/analyze` 1.6 秒返回 3 原子 → `/modality` 200 → 面板「舌象 3」 |

三条瑕疵（都不影响当前运行）：

**1. `/analyze` 的返回不是合法的 `tongue_atoms.v1`**

`contracts/tongue_atoms.v1.json` 声明 `additionalProperties: false`，但客户端在契约字段外追加了 `image`：

```python
# client/src/tcm_client/app.py:113
result = dict(payload)
result["image"] = stored.as_payload()   # sha256 / width / height / captured_at
```

`TongueCapture.vue:134` 又把这个整体当 `payload` 提交给 `/modality`，于是**送到推理端的 payload 不合契约**。
现在能跑是因为后端 `contracts._validate` 只校验必填字段、不拒绝多余字段，而且这份 `image`
会被 `save_payload` 归档进 `raw_payload`（其实有用）。

两个收口方向：契约里加可选 `image`；或前端提交前剥掉（会丢归档元数据）。
风险只在「以后谁按 JSON Schema 验一次」——目前没有这样的调用方。

**2. 上传先全量读进内存再判大小**

```python
raw = await file.read()                      # 先全读
if len(raw) > resolved.max_upload_bytes:     # 15MB 上限在这之后才生效
```

本地客户端风险低；若将来开放浏览器直传，应改流式或先看 `content-length`。

**3. 两处自我不一致**

- `StoredImage.reused`（内容哈希去重是否命中）算了但 `as_payload()` 没带，死字段。
- `LocalTongueEngine.available()` 在状态查询里 `os.environ.setdefault("TCM_TONGUE_DIR", ...)`，
  一个 GET `/capabilities` 会改全局环境变量。

**关联行为（已定不改）**：会话到 `formulated` 之后上传舌象被拒 `409 stage_not_editable`。
放行意味着「出方后补客观证据应重新辨证」，状态机要多一条失效路径，初赛前不值得。

### A18 知识全量图化，`TCM_Meta` 只剩版本号　`已修`（2026-11-30）

**起因**：三个可验证的问题，不是风格问题。

1. `TCM_INCOMPATIBLE_WITH`(88) / `TCM_ANTAGONIZES`(7) 边**全仓无读者**，判定读的是
   `safety` Meta 里的规则表——同一份十八反有两份真相。
2. 建边时 `MATCH (h:TCM_Herb) WHERE h.name = ...` 匹配不到库外药名，**静默丢边**：
   十八反应 118 实建 104（缺大戟/藜芦），十九畏应 35 实建 24。今天没出事只因为没人读边。
3. 396KB 的 Meta 里 367KB 是节点数据的副本（herbs 272KB / syndromes 57KB / l1 38KB）。

**做法**：按 `tcm_backend/inference/docs/superpowers/specs/2026-11-30-safety-graph-full-projection-design.md`
一期做完。禁忌规则/红线/原子组投影成节点与边，妊娠分级与炮制成 `TCM_Herb` 属性；
`l1`/`syndromes` 改由节点重建（嵌套字段在节点上是 JSON 文本，逐字段 `json.loads`）；
仓储接口收敛为「数据形状」的 5 个方法，判定留在 Python（图取集合）。

**验证**：

- `MATCH (m:TCM_Meta) RETURN m.key` = `['bundle_version']`
- `verify=ok`：`taboo_rules=24 red_flags=12 incompatible=88 antagonizes=9
  forbids=148 unresolved_forbidden=27`
- **双实现一致性测试** `tests/test_repo_parity.py`：17 个方剂 + 1 组辨证快照，
  内存仓与图仓的 `SafetyReport` 逐字段相等。它抓出并修掉了两处真差异
  （半夏被别名覆盖、库外名被内存仓自造边），没有改断言迁就实现。
- 全量 **433 passed / 5 skipped**；端到端回归仍是
  `脾胃虚寒（弱）证 → 附子理中汤`（备选四君子汤）。

**残留风险（记档，未修）**：

- 21 个库外写法 / 27 条「规则×药材」条目建不出 `TCM_FORBIDS` 边（藜芦、大戟、犀角、
  生地、熟地等），这些禁药条目永远不会触发。`verify` 打印 `unresolved_forbidden=27`，
  不进图也不假装支持。今日影响为零：方剂来源只有 23 个证型的指南方，117 味里
  仅 3 味库外，其中只有五灵脂被规则引用（已补进药材表，十九畏 SW-09 恢复）。
- 妊娠清单里 10 个药名无药材节点，图上 forbidden/caution 各只有 30 个（清单 40/35）。
- `safety_rules.json` 的 `extended_pairs` 未投影到图（18 反/19 畏只投影 `pairs`）。
- 同方含「甘草+炙甘草+甘遂」时，文案显示的药名可能与旧实现不同（`炙甘草+甘遂` vs
  `甘草+甘遂`）；规则、级别、报告次数均不变。

**副产物**：药材表重建时修好了它落后于证型表的旧问题，`contains` 边 92462 → 92654。

## B. 旧原型（`tcm_experiments`）

### B1 国标补数据的三处不一致　`部分已修`

时间线：11-25 一串提交
（`cfcbf0a` 设计 → `61a3e0e` 10 个原子 → `a63170e` 四证补判据 → `f8cb709` 三新证型
→ `c8b5b10` anchors → `2f10246` 修 L2 挂载 → `8825dcd` dose 归一）。

| # | 不一致 | 状态 |
|---|---|---|
| ① | **补完知识层没重导 bundle** → 26/112 vs 23/102（同 A9） | 未修 |
| ② | **三个新证型的典籍初筛用了另一套逻辑**，与 11-14 那套（top100 三路融合 + 230 条三值标注 + anchors）不同口径，标注结果不可比 | 未修（讨论后决定重做标注） |
| ③ | **L2 挂载错判**：初稿判「6 项拒绝挂载」，实际只有 3 项对（`畏寒肢冷→恶寒`、`五心烦热→发热`、`懊憹→烦躁`）；`渴不多饮`(L2 1307) 和 `嗳腐`(L2 4581) 有独立条目应挂载，`渴喜冷饮` 根本不在 L2。后果：`口渴`(1083) 一度被 `L1-S016/S070/S078` 三个原子同时挂载 | 已修（`2f10246`）+ 守护测试（`9a25303`） |

**另两处已修的小问题**：条款号归属（编号标在条目前而非后，`52bb6fb`）；
指方剂量字段归一为 `dose` 对象（`8825dcd`）。

**可回滚点**：国标提交在 `master` 上，前一个是 `cfcbf0a~1`。**不建议整体回滚**——
会连 `2f10246` 的 L2 修复、`9a25303` 的守护测试、`8825dcd` 的 dose 一起丢掉。
该做的是重导 bundle，不是退回。

---

### B2 改了标注方式但没改建索引脚本　`已修`

**现象**：标注产出 `syndrome_formula_fit.json`（首推 31 / 可用 234），
但 `build_ancient_index.py` 只做了 `strong = 方名 in (首推 ∪ 可用)`，
档位在索引和图边上全部丢失。S-01 首推 1 条、可用 25 条 → 索引里 26 条 `strong: true`，看不出差别。

**处置**：`build_fit_index.py` + 图边改 5 字段（同 A10）。

---

### B3 强映射门槛曾失效　`已修`

**实测**：S-09 胃络瘀阻证 95 条强映射，占它 100 个候选的 **95%**。
`evidence ≥ 0.10` 对活血类方太容易达标，门槛几乎不筛东西。

**处置**：收紧为「命中判据项 ≥ 2 且至少 1 项主症」（`c7e865c`），
且判读与分档分离：agent 只判客观维度，档位由 `etl/derive_fit_tiers.py` 推导。

---

### B4 典籍先验映射本身不可靠　`待定`　用户已倾向去掉

**现象与证据**：
- 全量 780 条（26 证 × top30）由 6 个 agent 并行判读，
  **跨 agent 口径有波动**（同一 S-01：单 agent 判 3 条首推，并行只判 1 条）；
- `confirmed_by` 全为 null，是待专业人员复核的初稿，不是人工标注；
- 结果是 首推 31 / 可用 234 / 不标 442 / 无关 72 / 信息不足 1。

**规则疏漏**：v2 标注标准丢了 11-14 原有条款「无关：…或现代中成药」，
而 `anchors` 豁免全部清洗关卡 → 265 条强适配里有 **10 条《中国药典》出处，其中 2 条是首推**
（S-06 左金丸、S-17 四神丸）。补规则重标会让 **S-24 变成 0 条标注方**。

**用户判断（2026-11-29）**：这类映射需要专业中医知识，靠「程序粗筛 + agent 标注」不合适。
**建议去掉典籍先验，只保留指南推荐方剂**；典籍改为线上由 agent `search_ancient` 检索，
定位是「相似推荐」而非专业诊断建议。

**处置**：`待定`。若采纳，`syndrome_formula_fit.json` 与 `TCM_MATCHES` 的标注边整体退役，
A6 的「首推优先排序」也一并失效——两件事必须一起定。

---

### B5 实验残留清单　`不修`（保留作实验证据）

分支现状：`tcm_experiments` 只有 `master` 与 `feat/formula-fit-labels` 两个分支，
`tcm_backend` 三个子仓库都是单分支（`inference:main` / `client:master` / `tongue:main`）。
**没有可辨别的「遗弃分支」**，实验残留都在代码开关与脚本里：

| 残留 | 说明 |
|---|---|
| 舌象模型 v5 / v17 / v24 三档 + `dual_caps.json` 阈值 | 苔腻阈值 `.876` 是拍定值；v5 给 .99 的图 v17 给 .56 |
| `--tongue-fix` 与 `--tongue` 同时用会互相覆盖 | 11-22 记录的遗留项，未修 |
| `eval/` 下 30+ 脚本与 jsonl | 历史归因用（`channel_attribution` / `ancient_relevance_round*` / `cases_*`） |
| `agent/rerank.py` + BM25 路径 | 与静态索引并存，默认走 json 后端 |
| 根目录误创建文件 `--filename=constitution_result.png` | 可直接删 |

**判别「哪些实验有效」的准绳**：以正式项目（`tcm_backend/inference`）实际采用的路径为准，
其余只作方法论记录。

---

### B6 需要区分「有效结论」与「废弃路径」

| 结论 | 状态 |
|---|---|
| 短清单（语义 + BM25 三路并集）+ LLM 精筛 优于纯词法 | **有效**（正式项目采用，独立集 F1 .816 vs 词法+LLM .777） |
| 四层词面匹配 + 否定检测 | **已放弃**（11-27 明确），仅存于批量/CLI 路径 |
| 55 例 top-1 51/51、裕度 .192 | **有效**，但测的是词表命中率，不是临床准确率 |
| 多模态只在排序与易混证型区分上有价值（去多模态 → 配对判别 0/2） | **有效** |
| 原子合并组不可省（去痞满/胀满合并 → 档位 40/52） | **有效** |
| 典籍先验映射 | **存疑**，见 B4 |
| 中成药输出 | **关闭**，见 A7 |

---

## C. 已修但高频复发的坑

| 坑 | 后果 | 已固化的防线 |
|---|---|---|
| 原子只改 `knowledge/l1_symptoms.json`，没进 `etl/build_l1.py` 的 L1 定义表 | 脉象原子曾整体丢失 | plan 关键约束第 1 条 |
| 派生数据不按序重建 | 哈希校验失败 / 数据不同步 | plan 关键约束第 2 条 |
| `derive_caps` 覆盖手写 `cap_basis` | 实测依据（`n=`/`AUROC`）丢失 | plan 关键约束第 3 条 |
| 状态字段声明成 `object` | pydantic 序列化成 dict，`isinstance` 全失效 | 11-24 已改具体类型 |
| `payload.update(initial_state(...))` 覆盖本轮 messages | 用户那句话整轮丢失 | 11-24 已修，顺序写进 docstring |
| `tools_node` 回写白名单漏字段 | 工具白跑 | 11-24 加 `emr` 时踩过 |
| `.env` 残留 JWT 密钥 | `test_missing_jwt_secret_is_rejected` 失败 | 跑全量前 `mv .env .env.bak` |
| FastAPI 查询参数与服务层不同名 | 静默忽略 | 必须 `Query(alias=...)` |
| Neo4j 4.2.1 同 session 连续自动提交 | `InvalidBookmark` | 每条语句独立 session |
| HF 联网校验静默挂住 | 离线 9s / 联网 >60s | `local_files_only=_cached_snapshot()` |

---

## D. 证据索引

| 主题 | 定位 |
|---|---|
| 国标设计 | `docs/superpowers/specs/2026-11-25-gb-syndrome-criteria-design.md` |
| 国标实施计划 | `docs/plans/2026-11-25-gb-syndrome-criteria.md` |
| 典籍标注设计 | `docs/superpowers/specs/2026-11-26-formula-fit-annotation-design.md` |
| 正式项目待办 | `docs/INFERENCE_PROJECT_SYNC_BACKLOG.md`（9 项） |
| 方法固有局限 | `docs/LIMITATIONS_AND_ROADMAP.md` |
| 答辩口径 | `docs/MEETING_BRIEF_2026-11-22.md` |
| **Agent 自评 12 条** | `../tcm_backend/inference/docs/agent-feedback-2026-11-24.md` |
| 对话出处 | 11-26 00:19 / 00:43 / 00:51 / 02:34 / 02:40 / 02:57 / 03:04；11-27 20:xx（词面路径放弃） |

另有一份独立的「Agent 自评」留档，来自 2026-11-24 首个跑通会话（患者「小豆包」）：
`tcm_backend/inference/docs/agent-feedback-2026-11-24.md`。
12 条建议里有 4 条与本登记册重合（主诉 #1=A3、阴性症状 #4=A5、召回质量 #5=A9、原子粒度 #9=B1），
另 8 条是工具与提示词层面的独立意见（`other_mentions` 不透明、追问缺通俗问法、
`get_session_state` 缺失、relevance 空字段、医生端/患者端张力等）。

关键 commit：`cfcbf0a` `61a3e0e` `a63170e` `f8cb709` `c8b5b10` `2f10246` `9a25303` `8825dcd`
（国标与数据修正）、`c7e865c` `8b9403b` `f72a28a`（标注与索引重写）。

---

## E. 处置建议

### 初赛前（48 小时内，只做低风险）

1. **A3 主诉改 agent 填** —— `已修`（`f3a3655`）
2. **A2 `render_context` 挪末尾** —— `已修`（`f3a3655`）
3. **A4 删四层词面匹配** —— `已修`（`5605d00`）
4. **A5 补 `exclude_symptom`** —— `已修`（2026-11-30，`b2152b6…f32410a`），判据打分未动

### 决赛前（按序）

1. A9 重导 bundle + 同步文案（否则新数据永远到不了线上）
2. A6 线上按 `fit_tier` 排序（否则标注白做）
3. A1 去 bundle 依赖（含 manifest 加 formula_id）
4. A8 `resolve_atom` 去掉静默兜底
5. A4 清理四层词面路径（需同步重跑 55 例基线）
6. B4 决定典籍先验的去留

### 明确不做

- 回滚国标提交（会丢 L2 修复与 dose 归一）
- 初赛前改召回算法 / 提示词（改坏没时间回滚）
- 为 780 条典籍标注做人工复核（需专业中医知识，比赛定位不要求）

---

## F. 工作约定（2026-11-29 定）

1. **不在正式项目里做实验。** `tcm_backend` 的测试只检查**逻辑正确**——阶段门控、写入语义、
   错误信封、安全拦截——**不对比指标**（不跑 top1 / AUROC / 召回率）。
2. 要做效果对比，把原实现照搬到 `tcm_experiments` 里跑，结论再回正式项目落地。
3. 正式项目只接受结论，不接受「先试试看」的算法改动。
4. 代码不替模型做自然语言判断：不分句、不识别否定、不拼 query。

---

## G. 决赛候选：知识层存储与在线编辑

> 提出于 2026-11-29。**初赛不做**，仅记录方向与前提，避免决赛前重新推导。

### G1 事实：图现在没被当图用

`Neo4jRepository` 里只有 **2 条 Cypher**，且都是全表取：

```python
META_QUERY = "MATCH (m:TCM_Meta) RETURN m.key AS key, m.payload AS payload"
# 另一条：MATCH (h:TCM_Herb) RETURN ...
```

启动时把 8 份 JSON blob 全读进内存（`self._meta`），之后 `syndromes()` / `herbs()` /
`safety()` 全部从内存返回，**一次图查询都不发，没有一条多跳**。

所以「上 Neo4j」在当前实现里等于「用图数据库当 KV」。几十个证型 + 单跳查询，关系库足够。
`KnowledgeRepository` 是 18 方法的 Protocol，已有 `InMemoryRepository` / `Neo4jRepository`
两个实现——加 `SqliteRepository` 属接口内替换，不动业务代码。

### G2 为什么要换（不只是可编辑）

**数据量没有上限。** 国标 GB/T 16751.2-2021 共 **2060 个证候**，现在只收录 23 个。
一旦允许用户按病种扩范围，就是 90 倍量级：判据项从 ~160 条涨到上万条、原子从 102 涨到上千。

在这个量级下：

| 手段 | 撑不撑得住 |
|---|---|
| 8 个 JSON blob 全量进内存 | 内存与加载时间线性膨胀，每进程一份 |
| 无索引的编辑（改一条要重写整份文件） | 并发编辑必然互相覆盖 |
| 没有事务 | 改到一半失败 = 数据损坏 |

SQLite 一次解决三件：**部分加载（按证型/原子查询）+ 行级编辑 + 事务**。这才是换存储的真实理由，
「可编辑」只是它带来的能力之一。

### G3 目标不是换存储，是可编辑闭环

真正的缺口有四件，换存储只解决其中半件：

| 缺什么 | 现状 |
|---|---|
| 编辑接口 | 没有，只能改 `knowledge/*.json` 再重导 |
| 写入校验 | 只有离线 `etl/validate_knowledge.py`，在线不跑 |
| 版本与快照 | `knowledge_version` 字段有，但只记录、没用于隔离 |
| 权限与审计 | 无。谁改了什么、能不能回滚都是空白 |

### G4 已明确的两个前提

**① `atom_id` 唯一且不变。** 这样证据引用不会断，改原子名/释义/挂载不影响历史证据的指向。
（用户 2026-11-29 指出，采纳。）

**② 版本号 + 会话冻结。** 判据文本、门槛、打分权重可改，但**改了会让旧会话的 `diagnosis`
语义变化**。必须：会话绑定 `knowledge_version`；知识变更只对新会话生效；旧会话要么冻结，
要么显式「按新版本重新辨证」。`InferenceState.knowledge_version` 已有，缺的是隔离逻辑。

### G5 还需要定的

1. **在线校验**：写入前跑同一套规则（门槛可达性、原子存在性、条款号完整、禁忌药名可解析）。
   新图谱踩过「门槛高于判据项数 → 证型永不 confirmed」，这种错在线改没人拦。
2. **安全规则分级**：禁忌/毒性**放宽**必须受限（直接是医疗风险），**加严**可自由；至少留 diff 与回滚。
3. **保留「从 bundle 导入」**：SQLite 是 bundle 的运行期投影，不是替代品。否则数据来源变成
   「某天某人手工改过库」，离线不可复现、出包与评测都失去基准。
4. **古籍向量仍走文件**（`vectors.npy` 41MB），不进 SQLite；除非将来换 sqlite-vec，但无必要。

### G6 建议顺序

1. `SqliteRepository`（18 方法，接口已定）——行为等价重构，可先用现有测试回归
2. `knowledge_version` 表 + 每次修改存快照
3. 编辑接口 + 复用离线校验
4. 审计与回滚
5. 最后才是「专家可改」的界面

也可以先进 3–5（在现有 blob 上跑通编辑闭环），再换存储——产品逻辑先验证，重构放后面。

### G7 顺带收益：镜像

少一个服务、少一份 heap/pagecache 配额，启动从「等 Neo4j 就绪」变成毫秒级。
对 2C2G 与「上传-改-再上传」的循环都是实打实的。

---

## H. 实施收口（2026-11-29 夜）

A8 / A13 / A14 / A15 四项已落地，分支 `feat/agent-tool-contract`（`tcm_backend/inference`），
前端在 `tcm_frontend` 的 `master`。全量 **351 passed / 18 skipped**。

| 项 | 关键 commit |
|---|---|
| A14 典籍两步 | `c22d148` 状态字段 → `6917c00` 收窄检索签名 → `1d65e06` 去判定 → `a5016f8` 出方不跑古籍 → `7bdfecb` search 加 top_k → `42bbcf3` recommend_ancient → `2c6f227` 阶段与提示词 → `8d05682` 删 fusion → `8a73956` 快照 |
| A13 库外表述 | `d028e52` 状态字段 → `03f3b2d` record/forget → `3d14a72` 快照去伪原子 |
| A8 精确名 | `fad5f40` resolve_atom 严格化 → `fe4952e` 删 term_index 全链 |
| A15 禁忌 | `478789b` profile 上移 → `51c674d` 触发口径 → `5e50729` 每轮注入 → `b51342a` 数据与包 `2026.11.29.4` → `5850db2` 妊娠文本识别 |

**实施中发现并修掉的两个计划外问题**：

1. **档案通道**：`AgentState` 是 TypedDict，langgraph 对未知输入键静默丢弃，单靠
   `_payload` 塞 `profile` 到不了 `inference`。补了 `AgentState.profile` channel，
   由 `context` 节点折进 `inference.profile`。
2. **妊娠清单仍不生效**：`pregnancy` 块只看 `profile.pregnant` 布尔值，而患者表没有
   这一列。改为布尔优先、其次读档案文本（仍不读对话）。`5850db2`。

**实施中新发现的既有缺陷（未修，记录在案）**：

- `redflag` 原来在文本为空时早退，导致只看档案的 RF-06（年龄>40）永不触发；本轮已随
  `5e50729` 一并修掉。
- `safety.py` 的未知 `trigger_type` 只能进 `SafetyReport.reasons`（纯函数拿不到 audit），
  与设计写的「写 audit」有出入，实现取前者。
