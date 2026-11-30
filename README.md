# 功能性消化不良（FD）辨证与选方辅助系统（旧原型）

> 本仓库是**旧原型 / 实验仓**；初赛正式项目在 `../tcm_backend/inference`（独立仓库）。
> 系统是什么、不是什么，以 `uv run python main.py --scope` 的输出为准。
> 原 README 全文已移至 `docs/archive/README-old.md`（事实与数字未删改），文档导航见 [`docs/INDEX.md`](docs/INDEX.md)。

## 1. 定位与范围

当前范围：**5 个病种、23 个证型、6 份判据文档**。
病种：功能性消化不良、慢性胃炎、胃食管反流病、肠易激综合征（泄泻型/便秘型）、消化性溃疡。
文档：WFCMS FD 指南、慢性胃炎共识 2023、GERD 共识 2023、IBS 共识 2024、
消化性溃疡共识 2017、萎缩性胃炎癌前病变共识。

证型不绑病种：同名证型（肝胃不和、脾胃湿热、脾胃虚寒）只保留一个条目，
判据按两份文档取并集，`diseases` 与 `sources` 分别记录适用病种与出处。
任何一条证型判定与方剂推荐，都能回溯到该指南的具体条款号。

**不覆盖**：慢性胃炎、肠易激综合征等任何其他脾胃病种；胃阴不足、胃络瘀阻等
其他证型；疾病诊断（不区分 FD 与慢性胃炎，需胃镜）。

**仍未覆盖**呕吐、呃逆、噎膈、腹痛（独立病种）、痢疾——这五个病种只有教材式描述，
没有「主症/次症」分级判据，不匹配本系统的判定门槛，因此不应表述为「脾胃专病全覆盖」。
每次扩展证型或病种，必须同步更新 `knowledge/syndromes.json` 的 `scope` 字段。

知识层 **102 个原子**：问诊 69、舌象 22、脉象 11（见 `docs/MEETING_BRIEF_2026-11-22.md`）。

数据来源：6 份指南共识的判据原文（`knowledge/syndromes.json`，证据逐字摘自指南）；
`data/prescriptions.json` 21,060 条原始方剂 → 20,989 首可用语料；
`knowledge/herb_properties.json` 707 味药材 + 13,516 条药名归一表；
SymMap 药材表（`etl/build_herbs.py` 首次运行下载）；
舌象权重与 cap 表来自独立训练项目 `../tongue-train/out`；
55 例 gold set 在 `eval/cases.jsonl`。完整底座见 `docs/PIPELINE_REPORT.md` §1。

## 2. 当前状态（初赛）

- `release/prelim` 停在 `37b305c`（2026-11-23 15:41），产出 `dist/bundle-2026.11.23.1`：
  23 证型 / 102 原子 / 20,989 首语料。
- `dist/bundle-2026.11.29.3` 为 **9 个文件**（8 份 knowledge + `corpus/corpus.jsonl`），
  去掉了 `index/ancient_index.json`；正式项目侧 commit `4700845` 配套。
  详见 `docs/PRELIM_RELEASE_STATE.md`。
- 国标补数据（26 证型 / 112 原子）与典籍强标注在 `feat/formula-fit-labels`，**不进初赛交付**。
- 图谱后端是原型验证：默认 `backend="json"`，图谱路线需显式启用；
  `--backend graph` 在图不可达 / 缺凭据时明确报错、不静默回退，BM25 回退仅 JSON 后端支持。

## 3. 目录结构

| 目录 | 职责 |
|---|---|
| `data/` | 原始数据（只读，不入库） |
| `knowledge/` | 人工知识层：证型、症状、药性、安全规则 |
| `etl/` | 离线加工：建索引、建语料、校验（`build/` 被 gitignore 占用，故用此名） |
| `agent/` | 在线链路，每模块纯函数 |
| `model/` | 舌象模型推理与探针 |
| `eval/` | 评测脚本、冻结集与报告（实验记录，不逐条展开） |
| `graph/` | Neo4j 镜像、快照与等价校验（原型验证） |
| `tests/` | 单元与集成测试 |
| `docs/` | 当前文档；`docs/archive/` 存放实施计划、设计文档与原 README |
| `dist/` | 发布包产物 |
| `.workbuddy/memory/` | 工作记忆固定位置，不随文档归档移动 |

五段链路：`症状归一 → 证型推断 → 方剂召回与重排 → 安全校验 → 双端输出`
（`normalize → diagnose → retrieve/rerank → safety → compose`）。
安全校验按优先级执行：红旗症状 → 妊娠/哺乳 → 十八反十九畏 → 毒性 → 症状与证型禁忌；
命中即降级或拦截，不做静默替换，患者端永不输出剂量（由测试锁定）。
约定：`agent/` 各 stage 只接受并返回 `agent/models.py` 的 dataclass，不做 I/O，数据在 `pipeline.py` 注入；
舌象标签体系遵循 `GB/T 40665.1-2021 §5.2.13` 四轴（舌色/舌形/苔色/苔质）。

## 4. 怎么跑原型

```bash
# 1. 构建知识层（首次运行需要，会下载 SymMap 药材表）
uv run python etl/build_l1.py
uv run --with openpyxl python etl/build_herbs.py
uv run python etl/build_corpus.py
uv run python etl/derive_caps.py --write      # 用舌象模型实测结果覆写 recognition_cap

# 改了知识层后同步派生数据，否则图谱/古籍索引哈希校验会失败
uv run python -c "from graph.export_snapshot import export; from pathlib import Path; export(Path('graph/snapshot'))"
python etl/build_ancient_index.py             # 需 GPU / conda py310 + 本地 BGE 缓存

# 2. 校验 + 测试
uv run python etl/validate_knowledge.py       # 交叉校验，应 ERR 0
uv run python etl/smoke_test.py               # 复现设计文档的演算示例
uv run python -m unittest discover -s tests -t .

# 3. 跑一次诊疗
uv run python main.py "最近吃不下饭，肚子胀，大便不成形，没力气" --trace
uv run python main.py "胃胀，两胁胀，爱叹气，心烦，生气后加重" --pregnant
uv run python main.py --click L1-S008,L1-S014 --tongue L1-T002 --pulse L1-P001 --json
uv run python main.py "胃脘隐痛，喜温喜按，大便溏" --tongue-image 舌头.jpg --tongue-shape
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --backend graph --trace  # 需本机 Neo4j

# 4. LLM（可选，默认关闭）
export DASHSCOPE_API_KEY=sk-xxx
uv run python main.py "最近吃不下饭，肚子胀" --llm          # 只改患者端（推荐）
uv run python main.py "最近吃不下饭，肚子胀" --llm-all      # 两端都改（token 约 5 倍）
uv run python main.py "吃完就鼓包" --llm-atoms               # LLM 识别症状（约 600 token/次）
uv run python main.py "胃隐隐地疼，一吃凉的就加重" --llm-atoms --fusion  # 典籍语义召回 + 融合仲裁
# 短清单要加载 bge 句向量（torch）；uv 环境无 torch 会回退全表（更贵但可用）

# 5. 评测
uv run python eval/eval_all.py                 # 全部指标 + 阶段验收，退出码 0 = 8 项全过
uv run python eval/run_eval.py --verbose       # 55 例 gold set × 5 组配置
uv run python eval/colloquial_eval.py          # 口语输入（96 条冻结集，dev + holdout）
uv run python eval/atom_eval.py                # 独立评测集（240 句，另一模型生成 + 另一 Agent 盲标）
```

舌象照片走 `agent/tongue_infer.py`：两个 ResNet50，v17（384，舌色/苔色/厚薄/苔腻）
+ v24（384，8 个舌形头）；权重默认在 `../tongue-train/out`，可用 `TCM_TONGUE_DIR` 覆盖。
主仓 uv 环境无 torch 时自动找带 torch 的解释器（`TCM_TORCH_PYTHON` 可指定），找不到就降级，
不影响纯文本辨证。默认不输出舌形（正常舌图也可能误报，见归档决策文档 §20）；
`--tongue-fix` 支持 present / absent / not_assessed 三态并追加审计日志，脉象仪报告可用
`--pulse-report` 直接喂入。实测单张延迟 22 ms（含解码与预处理），显存 0.25 GB。

## 5. 关键机制与实测

**口语输入**：`agent/normalize.py` 分层匹配，不靠固定短语子串。L1 精确（1.00）、
L2 虚词剥离（0.90）、L3 字符 2-gram + 端字护栏（0.75）、L4 正则模式（0.90）、
L5 LLM 闭集仲裁（0.85）；低于 0.85 只是线索，证据不足时不出方而输出追问清单
（`result.insufficient` + `result.followup`）。240 句独立集实测：纯词法 recall 0.458，
加 L5 后 dev 0.80（F1），L3 在陌生措辞上几乎零贡献；prompt 压到约 600 token（原 2,192），
短清单召回 0.988。设计见 `docs/archive/specs/2026-11-14-symptom-atom-matching-design.md`。

**古籍同类方索引**：默认走离线静态索引（语义 + 词面 + 组成三路融合），不构建也能用，
自动回退 BM25。覆盖口径：全库 20,989 → 形态清洗池 14,835 → 落盘去重 1,180 首（全库 5.6%）。
`--ancient-k` 只改变佐证方条数，不改辨证、指南方与安全校验。
`--fusion` 并行跑「患者描述 → 功效段」两路语义召回（覆盖 14,835 首），由 LLM 判定去留；
判定 prompt 采用 P1 待审计形态，干净样本误杀 0.950 → 0.700、方向冲突检出率 0.800 不变。
230 条人工标注实测：top5 无关率 44.3% → 12.2%，有贴切方的证型 17/23 → 23/23，
实际输出 top2 无关率 37.0% → 8.7%。设计见
`docs/archive/specs/2026-11-15-fusion-and-semantic-ancient-retrieval-design.md`。

**方剂语料纠正**：`knowledge/corpus_variant_corrections.json` 收录 16 条人工判读的同名异方纠正项；
`knowledge/treatment_lexemes.json` 把 35 个复合治法词拆成语素，并标注 108 组强方向冲突语素对
（治法语素权重 6.0、症候词 1.0）。

**LLM 层**：只改「证型通俗解释、判断依据、方剂清单」；生活建议（指南 §8 原文）、
就医提示、出处、免责声明由模板拼接，模型碰不到。改写后过四道校验（药名幻觉、剂量幻觉、
患者端临床泄漏、专业结论丢失），任一不过退回模板，诊疗流程永不中断。
实测 29 例采用率 29/29，单例 517 token，全量评测 22k token（含缓存）；
医生端改写收益低而 token 占一次诊疗的 81%，默认只改患者端。

**评测结果**（55 例 gold set 消融）：

| 配置 | Top-1 | 档位 | 配对判别 | 裕度均值 |
|---|---|---|---|---|
| 完整链路 | 51/51 | 52/52 | **2/2** | **0.207** |
| ① 去多模态 | 49/51 | 52/52 | **0/2** | **0.126** |
| ② 去档位门控 | 51/51 | 52/52 | 2/2 | 0.198 |
| ③ 去古籍检索 | 51/51 | 52/52 | 2/2 | 0.201 |
| ④ 去痞满/胀满合并 | 48/51 | **40/52** | 2/2 | 0.202 |

关键结论：多模态的价值在排序与易混证型区分，不在布尔门控——去掉舌脉后档位一致率不变，
但配对判别从 2/2 掉到 0/2，裕度从 0.207 掉到 0.126。完整报告见 `eval/report.md`。

**图谱原型**：55/55 例逐字段完全一致；单次 `run()` 堆峰值 13,573 KiB（JSON）→
3,868 KiB（图谱，下降约 72%），延迟 25 ms → 49 ms（网络往返，如实记录）。
详见 `graph/EQUIVALENCE_REPORT.md` 与 `graph/README.md`。

## 6. 已知局限与免责

逐级收窄的推理链（原话 → 原子 → 判据项 → 证型 → 方剂）每级都含相似性检索与经验阈值，
上游误差会被下游逐级放大且无法回退。实测 105 条受控样本上，判错的 14 例全部源于识别环节，
其中一半表现为「错误证型反而更有理」、一半表现为「两者平分」。
单点局限：古籍同类方检索精度不足，BM25 在 21k 古方上对「治法方向相同」判别力有限。
完整分析见 `docs/LIMITATIONS_AND_ROADMAP.md`。

> 这是验证可行性的原型系统：`--ancient-k`、`TOP_N=100`、三路权重、准入词表、
> Neo4j 版本与上述性能数字都只是原型取值，**不代表实际作品中的参数**。

本系统为辅助决策工具，输出仅供健康参考，不构成医学诊断或处方。用药须由执业中医师辨证后开具。

## 7. 文档导航与资产获取

文档总入口：[`docs/INDEX.md`](docs/INDEX.md)（当前文档表格、实验记录、历史归档、资产获取）。
历史全文：[`docs/archive/README-old.md`](docs/archive/README-old.md)；
实施计划与设计文档在 `docs/archive/plans/`、`docs/archive/specs/`；
演示脚本见 `docs/DEMO.md`，答辩口径见 `docs/MEETING_BRIEF_2026-11-22.md`。

网盘资产包：`tcm_experiments_assets_2026-11-30.zip`（含原始数据 `data/` 与舌象图像）。[tcm_netdisk](https://pan.baidu.com/s/1TCW1O7FQbFr1inlm1aJPLg?pwd=sd2q)，提取码 `sd2q`；解压到工作区根目录。
