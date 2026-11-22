# 功能性消化不良（FD）辨证与选方辅助系统

> **这个系统是什么、不是什么，以 `uv run python main.py --scope` 的输出为准。**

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
没有「主症/次症」分级判据，不匹配本系统的判定门槛。因此不应表述为「脾胃专病全覆盖」。
每次扩展证型或病种，必须同步更新 `knowledge/syndromes.json` 的 `scope` 字段。

## 快速开始

```bash
# 1. 构建知识层（首次运行需要，会下载 SymMap 药材表）
uv run python etl/build_l1.py
uv run --with openpyxl python etl/build_herbs.py
uv run python etl/build_corpus.py

# 1b. 用舌象模型的实测结果覆写 recognition_cap（cap 表来自训练项目）
uv run python etl/derive_caps.py --write
# 改了知识层后要同步派生数据，否则图谱/古籍索引的哈希校验会失败：
uv run python -c "from graph.export_snapshot import export; from pathlib import Path; export(Path('graph/snapshot'))"
/d/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_index.py   # 需 GPU

# 2. 校验 + 测试
uv run python etl/validate_knowledge.py     # 交叉校验，应 ERR 0
uv run python etl/smoke_test.py             # 复现设计文档的演算示例
uv run python -m unittest discover -s tests -t .

# 3. 跑一次诊疗
uv run python main.py "最近吃不下饭，肚子胀，大便不成形，没力气" --trace
uv run python main.py "胃胀，两胁胀，爱叹气，心烦，生气后加重" --pregnant
uv run python main.py --click L1-S008,L1-S014 --tongue L1-T002 --pulse L1-P001 --json
# 舌象照片直接进（双分辨率模型 224+384，自动降级到子进程跑 torch）
uv run python main.py "胃脘隐痛，喜温喜按，大便溏" --interactive 舌头.jpg
uv run python main.py "胃脘隐痛，喜温喜按，大便溏" --tongue-image 舌头.jpg --tongue-shape

# 4. LLM（可选，默认关闭）
export DASHSCOPE_API_KEY=sk-xxx          # DashScope 免费额度
uv run python main.py "最近吃不下饭，肚子胀" --llm        # 只改患者端（推荐）
uv run python main.py "最近吃不下饭，肚子胀" --llm-all    # 两端都改（token 约 5 倍）
uv run python main.py "吃完就鼓包，胸口火辣辣" --llm-atoms  # LLM 识别症状（约 600 token/次）
uv run python main.py "吃完就鼓包" --llm-atoms --atom-table full  # 高精度档（69 个原子）
uv run python main.py "吃完就鼓包" --llm-atoms --llm-model kimi-k3.1-pro  # 换模型（额度按模型算）
# 注：短清单要加载 bge 句向量（torch）。uv 环境没有 torch 会自动回退全表（更贵但可用）；
#     要走到「短清单 → LLM 精排」这条便宜路径，用 py310 解释器跑上面的命令。
uv run python main.py "胃隐隐地疼，一吃凉的就加重" --llm-atoms --fusion  # 典籍语义召回 + 融合仲裁

# 5. 评测与消融
uv run python eval/run_eval.py --verbose    # 55 例 gold set × 5 组配置
uv run python eval/run_eval.py --llm        # 额外测 LLM 改写采用率（消耗 token，有缓存）
uv run python eval/colloquial_eval.py       # 口语输入评测（96 条冻结集，dev + holdout）
uv run python eval/colloquial_eval.py --split dev --ablate fuzzy   # 机制消融
uv run python eval/atom_eval.py             # 独立评测集（240 句，另一模型生成 + 另一 Agent 盲标）
uv run python eval/atom_eval.py --llm-atoms # 同上，启用 LLM 仲裁层
uv run python eval/atom_eval.py --llm-atoms --model qwen3.8-27b   # 换模型
uv run python eval/model_compare.py --n 44  # 模型横评（消耗额度）
# 融合仲裁四实验：①零额度，②③需 LLM（py310 环境跑），④纯本地
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/fusion_eval.py recall   # ① 索引外方剂，零额度
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/fusion_eval.py recall --judge --n 20  # ① + 随机对照
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/fusion_eval.py opposite
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/fusion_eval.py injection
uv run python eval/fusion_eval.py regress
# verdict 判别力探针（规格 §20 / §21 / §23，均需 LLM）
# --atoms lex 复现历史数字；--atoms llm 用生产「粗筛+LLM精排」口径
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/verdict_probe.py --n 20 --atoms llm --workers 4 --skip-p2
HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/stealth_probe.py --n 20 --atoms llm --workers 4
uv run python eval/eval_all.py              # 全部指标 + 阶段验收（退出码 0 = 全过）

# 舌象模型评测（决策文档 2026-11-16-tongue-model-decision.md）
uv run python model/tongue/probe/label_coverage.py    # 15 标签 → 22 原子覆盖核算（纯 CPU）
/d/workspace/env/miniconda3/envs/py310/python.exe model/tongue/probe/eval_tongue.py --mode both
# 上一条需先把 data/舌象.zip 解到 .cache/tongue_probe/full（脚本会自动做）
```

## 口语输入（症状原子匹配）

患者用大白话描述时，`agent/normalize.py` 走**分层匹配**而不是固定短语子串：

| 层 | 机制 | 置信度 |
|---|---|---|
| L1 | 精确匹配（正名 / 口语说法 / 古籍术语 / 扩词表） | 1.00 |
| L2 | 虚词剥离后再匹配（`两边肋骨下面**也发**胀`） | 0.90 |
| L3 | 字符 2-gram 模糊 + 端字护栏（首字末字都必须命中） | 0.75 |
| L4 | 正则模式（诱因 / 时间 / 频次 / 程度 / 性质） | 0.90 |
| L5 | LLM 闭集仲裁（`--llm-atoms`；短清单 27 个原子，可切全表） | 0.85 |

低于 0.85 的命中只是线索，**不计入「确证原子」**；确证证据不足时系统不出方，改输出追问清单
（`result.insufficient` + `result.followup`）。设计见
`docs/superpowers/specs/2026-11-14-symptom-atom-matching-design.md`。

**独立评测集上的实测**（240 句，另一模型生成 + 另一 Agent 盲标，见
`eval/atom_extracting/RESULT_ROUND1.md` / `RESULT_ROUND2.md`）：
纯词法原子 recall 0.458，加 L5 后 dev 0.80（F1），**模糊层（L3）在陌生措辞上几乎零贡献**。
单次调用的 prompt 已压到约 600 token（原 2,192），短清单召回 0.988。

```bash
uv run python main.py "胃里老是隐隐地不舒服，捂着热乎乎的就舒服点儿" --trace
uv run python main.py "最近工作忙，天天加班到很晚" --trace   # 无关输入 → 正确拒答
```

## 古籍同类方索引（可选，默认自动生效）

古籍佐证方默认走离线构建的静态索引（语义 + 词面 + 组成三路融合）。
**不跑下面这条命令也能正常出结果**，会自动回退到 BM25 并在 `--trace` 里说明。

```bash
# 离线构建：需 conda py310 + GPU，模型用本地缓存的 BAAI/bge-small-zh-v1.5
# 默认每证型落盘 top100（去重 612 首 / 2.4 MB）；--top-n 50|100|200 可调
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  D:/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_index.py

# 在线默认仍输出 2 首；--ancient-k 可按需展开更大的候选池
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --ancient-k 10
```

在线侧仍是**零第三方依赖、纯 Python 查表**，模型不进在线链路。
索引含 6 个源文件/脚本的内容哈希，数据或权重变更后不重建会被判过期并回退。
`--ancient-k` 只改变佐证方条数，**不改辨证、指南方与安全校验**。

覆盖口径（当前构建实测）：全库 20,989 → 形态清洗池 **14,835** → 证型映射索引
落盘去重 **1,180 首**（全库 5.6%）。这里的「古籍」指**有权威性的典籍来源**、
不按年代筛；权威性由语料的 `authority` 字段量化（0.15 融合权重）。

### 典籍语义召回（配合 `--fusion`）

`--fusion` 会并行跑一条「患者描述 → 功效段」的**两路语义召回**（原话 + 原子古籍
同义词扩写，逐元素取 max），覆盖从 1,180 首扩到形态清洗池的 14,835 首，
再由最终融合的 LLM 判定决定去留。

词面路已从在线链路移除：它的词表取自知识库里已有的证型治法词、与离线索引
同源，实测 90% 的独有行都在映射索引里，对"挖掘无强映射方"没有增量；
挖掘额外典籍应看患者原本表述的语义，而不是词面强匹配（规格 §17）。

判定 prompt 采用 **P1 待审计形态**（规格 §20）：不标判据 ✓✗、不标症状来源
`(llm)/(exact)`，并在开头明确「上游结果可能有误，是待审计材料，请回到原话
独立核对」。实测干净样本误杀从 0.950 降到 0.700，方向冲突检出率不变（0.800）。
`eval/verdict_probe.py` 与生产共用同一段 `AUDIT_NOTICE`，避免两处措辞分叉。

**不跑下面这条命令也能正常用 `--fusion`**，只是语义召回会被跳过、只走映射路径，
`--trace` 里写明原因。

```bash
# 离线构建功效段向量（约 40 秒）：产物 15.2 MB 向量 + 5.7 MB 元数据，均不入库
HF_HUB_OFFLINE=1 \
  D:/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_func_index.py
```

设计见 `docs/superpowers/specs/2026-11-15-fusion-and-semantic-ancient-retrieval-design.md`。
语义召回只增不删：被判定拒绝的方不会影响映射路径原有的候选。

实测（230 条人工标注，见 `eval/RELEVANCE_CHANGELOG.md`）：
top5 无关率 **44.3% → 12.2%**、有贴切方的证型 **17/23 → 23/23**；
实际输出的 top2 无关率 **37.0% → 8.7%**。

### 同名异方纠正

`data/prescriptions.json` 里同名方名下收录了多个版本，绝大多数是同方加减，
少数是**另一个方**（如 `四君子汤` 名下混着「益气补肺。治肺损」的另一个方）。
`etl/build_corpus.py` 原先只按长度/剂量/药理作用择优，短而干净的异方常胜出，
导致这些方在语料里功效段属于别的方、组成却是对证方的组成。

`knowledge/corpus_variant_corrections.json` 收录人工判读的纠正项（16 条），
构建时优先按功效段特征词匹配、其次按条目序号兜底，两者都无则走原逻辑。

```bash
uv run python etl/build_corpus.py    # 重建语料（改纠正表后需重跑）
uv run python eval/corpus_variant_audit.py   # 粗筛疑似同名异方（需人工复核）
```

### 治法语素与方向互斥

`knowledge/treatment_lexemes.json` 把 35 个复合治法词拆成可在古籍功效段命中的
语素（古籍写「健脾和胃」也写「健脾」「和胃」分开，整串复合词匹配不到），
并标注 108 组**强方向冲突**语素对（温中↔滋阴、温补↔清热、润肠↔止泻、
降气↔升提、疏肝↔滋阴…）。评分时治法语素权重 6.0、症候词 1.0；候选命中
与本证型方向冲突的治法时扣分。表刻意保守——「疏肝与健脾并用」
「消导与补气健脾并用」这类常见配伍不算冲突。

> `eval/ancient_relevance.jsonl` 是已冻结的人工判读产物。
> `build_relevance_set.py` 会清空 `label` 重新生成候选，仅在需要新一轮标注时运行，
> 且 bm25 对照侧可能变化、需重新判读；`label_relevance.py` 应用的是既有标注表。

## 构建与召回总报告

`docs/PIPELINE_REPORT.md` —— 从原始语料到可推理图谱的完整构建路径、召回优化的
逐轮迭代与理由、图谱 Schema、6 条推理路径，以及效果测试接口：

```bash
uv run python eval/eval_all.py     # 效果测试主入口，退出码 0 = 8 项阶段验收全过
```

## 知识图谱后端（原型验证）

把 JSON 知识数据完整镜像进本地 Neo4j，并提供一条与默认 JSON 路线
**逐字段等价**的推理路线。设计见 `docs/superpowers/specs/2026-11-14-neo4j-migration-design.md`，
实施计划见 `docs/plans/2026-11-14-neo4j-migration.md`，完整说明见 `graph/README.md`。

```bash
# 凭据只走环境变量，不写入任何文件
export NEO4J_PASSWORD='<密码>'        # 必需
export NEO4J_URI='bolt://localhost:7687'  # 可选

# 快照已入库，重放导入不需要源数据 / GPU / 模型缓存
uv run python -c "from graph.import_to_neo4j import import_all; from pathlib import Path; import_all(Path('graph/snapshot'))"

# 双后端逐字段等价校验（55 例）+ 内存/延迟报告
uv run python graph/verify_equivalence.py

# 在线：默认仍是 json，图谱路线显式启用
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --trace
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --backend graph --trace
```

**验收结果**：55/55 例逐字段完全一致；单次 `run()` 堆峰值
13,573 KiB（JSON）→ 3,868 KiB（图谱，下降约 72%）；
延迟 25 ms → 49 ms（图谱有网络往返，如实记录，不美化）。
详见 `graph/EQUIVALENCE_REPORT.md`。

**边界**：默认 `backend="json"` 不变，图谱未设为在线主路径；
图不可达 / 缺凭据时 `--backend graph` 明确报错、不静默回退；
BM25 回退仅 JSON 后端支持。集成测试用
`TCM_GRAPH_INTEGRATION=1 uv run python -m unittest tests.test_graph_import -v` 开启，
默认全量回归不会重导 2.8 万节点。

> **这是验证可行性的原型系统**：`--ancient-k`、`TOP_N=100`、三路权重、
> 准入词表、Neo4j 版本与上述性能数字都只是原型取值，
> **不代表实际作品中的参数**，实际作品须按真实数据规模与部署条件重新确定。

## LLM 层怎么用

只有「证型通俗解释、判断依据、方剂清单」交给模型改写；
**生活建议（指南 §8 原文）、就医提示、出处、免责声明由模板拼接，模型碰不到。**

改写后过四道校验（药名幻觉、剂量幻觉、患者端临床泄漏、专业结论丢失），
任一不过即退回模板 —— 诊疗流程永不中断。默认只改患者端：医生端是结构化清单，
改写收益低而 token 占一次诊疗的 81%。

实测：29 例采用率 29/29，单例 517 token，全量评测 22k token（含缓存）。

## 评测结果

| 配置 | Top-1 | 档位 | 配对判别 | 裕度均值 |
|---|---|---|---|---|
| 完整链路 | 51/51 | 52/52 | **2/2** | **0.207** |
| ① 去多模态 | 49/51 | 52/52 | **0/2** | **0.126** |
| ② 去档位门控 | 51/51 | 52/52 | 2/2 | 0.198 |
| ③ 去古籍检索 | 51/51 | 52/52 | 2/2 | 0.201 |
| ④ 去痞满/胀满合并 | 48/51 | **40/52** | 2/2 | 0.202 |

关键结论：**多模态的价值在排序与易混证型区分，不在布尔门控**——去掉舌脉后档位一致率不变，
但配对判别（同文本、仅舌象不同）从 2/2 掉到 0/2，裕度从 0.207 掉到 0.126。

完整报告见 `eval/report.md`，分析见设计文档第 12 节。

## 目录

| 目录 | 职责 |
|---|---|
| `data/` | 原始数据（只读，不入库） |
| `knowledge/` | 人工知识层：证型、症状、药性、安全规则 |
| `etl/` | 离线加工：建索引、建语料、校验（`build/` 被 gitignore 占用，故用此名） |
| `agent/` | 在线链路，每模块纯函数 |
| `tests/` | 单元与集成测试 |
| `docs/superpowers/specs/` | 设计文档与舌象标签对齐报告 |

## 五段链路

```
症状归一 → 证型推断 → 方剂召回与重排 → 安全校验 → 双端输出
normalize   diagnose     retrieve/rerank    safety     compose
```

- **证型推断**严格实现指南判据（主症≥2 且 次症≥2），再做档内排序；舌脉按项级 `cap` 归一化，`cap` 由模型能力决定，仅在证据来自多模态时生效。
- **安全校验**按优先级执行：红旗症状 → 妊娠/哺乳 → 十八反十九畏 → 毒性 → 症状与证型禁忌。命中即降级或拦截，不做静默替换。
- **患者端永不输出剂量**，由测试锁定。

## 关键约定

- `agent/` 内各 stage 是纯函数，只接受并返回 `agent/models.py` 的 dataclass，不做 I/O；数据在 `pipeline.py` 注入。
- `knowledge/` 中的证型证据**逐字摘自指南，不得改写**。
- 舌象标签体系遵循 `GB/T 40665.1-2021 §5.2.13` 四轴（舌色/舌形/苔色/苔质）。

## 已知局限

完整分析见 **`docs/LIMITATIONS_AND_ROADMAP.md`**：这套系统是逐级收窄的推理链
（原话 → 原子 → 判据项 → 证型 → 方剂），每级都含相似性检索与经验阈值，
**上游误差会被下游逐级放大且无法回退**。实测 105 条受控样本上，判错的 14 例
全部源于识别环节（判据本身可分），其中一半表现为"错误证型反而更有理"、
一半表现为"两者平分"。

单点局限：**古籍同类方检索精度不足** —— BM25 在 21k 古方上对"治法方向相同"
的判别力有限，需在 W3 补「证型—功效」映射。

## 演示

会议/答辩演示脚本见 `docs/DEMO.md`（按场景组织，命令可直接复制）。

## 免责

本系统为辅助决策工具，输出仅供健康参考，不构成医学诊断或处方。用药须由执业中医师辨证后开具。

### 舌象输入（双分辨率模型）

判不出或只到"疑似"时，加 `--interactive` 会在控制台逐条问缺失的判据
（如「是否有『口干或口苦』？」），把回答补进点选症状后重新判定，最多 3 轮。
不指定该开关时行为不变，仍是单轮出结果。

`--tongue-image` 把照片直接送进流程：`agent/tongue_infer.py` 加载两个 ResNet50。

- **v17（384）**：四轴（舌色/苔色/厚薄/苔腻）
- **v24（384，单任务）**：8 个舌形头

医生可以逐项修正识别结果（舌象是证据，不是结论）：

```bash
uv run python main.py "脘腹痞闷，食欲不振" --tongue-image 舌.jpg --tongue-shape   --tongue-fix "L1-T018:absent,L1-T004:present" --reviewer 张医生
```

脉象仪报告可以直接喂进来（「平」按正常处理，复合脉自动拆开）：

```bash
uv run python main.py "胃脘隐痛" --pulse-report "弦,沉细" --pulse-raw "左寸浮取..."
```

`--pulse-fix` 无；舌象修正用 `--tongue-fix`，支持 present / absent / not_assessed 三态，原始模型输出保留在
`tongue_review.model_status`，每次修正追加写入审计日志。详见决策文档 §37。

先过质量门控：太小 / 找不到舌体 / 严重失焦直接拒绝并说明原因；偏暗偏色
略糊则照常识别但提示医生核对。详见决策文档 §36。

- **权重位置**：默认 `<仓库上级>/tongue-train/out`，用 `TCM_TONGUE_DIR` 覆盖。
  需要 `v5_nophone/model.pt`（224 槽）、`v17_tdx/model.pt`（384 槽）、`dual_caps.json`。
- **解释器**：主仓 uv 环境没有 torch，模块会自动找带 torch 的解释器
  （`TCM_TORCH_PYTHON` 可指定）；找不到就打印原因并降级——不影响纯文本辨证。
- **默认不输出舌形**：实测在"标注上完全没有舌形"的图上，按 0.5 阈值有
  TMC 32.7% / 手机批 83.2% 的概率冒出至少一个假舌形（详见决策文档 §20）。
  要舌形需显式 `--tongue-shape`，阈值按 `configs/shape_thresholds.json` **逐原子标定**
  （在负样本上取 5% FPR）。即便如此，标定阈值不跨来源——实测一张正常舌图
  仍会被判出"苔剥落 0.985"。详见决策文档 §20/§21。
- **cap 取交集**：模型 cap 与知识层 cap 都为正值才输出，避免把知识层判为
  "不可及"的原子送进打分（分母为 0 会污染 t_ratio）。
- **三态输出**：每个舌象原子返回 `present`（检出）/ `absent`（评估过、未见）/
  `not_assessed`（未评估）。后两种在打分上是等价的（缺失原子不贡献命中），
  但**报告里必须分开写**——把"没测"写成"阴性"在临床语境下是错的。
  `not_assessed` 的三种来源：模型无该输出头、cap=0、本次未开启舌形。

实测单张延迟 22 ms（含解码与预处理），显存 0.25 GB；详见
`docs/superpowers/specs/2026-11-16-tongue-model-decision.md` §18。
