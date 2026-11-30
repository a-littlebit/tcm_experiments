# 知识图谱迁移设计规格（原型验证阶段）

日期：2026-11-14
状态：设计已逐节确认，待书面规格审阅后进入实施计划
关联：`docs/archive/specs/2026-11-14-ancient-retrieval-index-design.md`（现有静态索引设计）

---

## 0. 本文的定位

本系统是**验证可行性的原型系统**。本规格描述的是"把 JSON 知识数据迁入 Neo4j，
并在图谱上重建一条与当前 JSON 路线等价的推理路线"这一原型验证工作，
**不是**实际作品的技术选型结论。所有取值、依赖、部署假设均以"能否验证可行性"
为判据，实际作品阶段须重新评估。

---

## 1. 背景与目标

当前 `run()` 依赖两个常驻对象：`Knowledge`（读 `knowledge/*.json`，合计 1.2 MB，
其中 `name_resolution` 有 13,516 条别名）与 `Corpus`（读 `.cache/corpus.jsonl`，
8.9 MB，并建 BM25 倒排索引）。加上 `.cache/ancient_index.json` 2.4 MB，
在线侧合计约 12 MB 的 JSON 常驻。

用户目标按确认顺序：

1. 把 JSON 文件数据**完整镜像**迁入知识图谱，典籍与药材都要建成节点
2. 用知识图谱构建一条**与当前 JSON 路线等价的完整推理路线**，算法尽量复用，
   但必要的检索下推到 Cypher 以提高性能
3. **本轮不把图谱设为在线主路径**；后续阶段再考虑用知识图谱做在线推理
4. 动机：减轻大 JSON 的常驻占用；知识图谱在比赛答辩中有讲点
5. 迁移脚本与数据文件必须保留，**确保可复现**

---

## 2. 原型参数声明（重要）

以下取值**全部是本原型为验证可行性所选，不代表实际作品中的参数**，
不构成实际作品的参数依据。实际作品须按真实数据规模、部署环境、并发条件
重新确定：

| 取值 | 本原型用途 | 为何不能外推 |
|---|---|---|
| `TOP_N=100`（每证型落盘候选） | 让索引覆盖 612 首便于对比 | 实际作品应据召回需求与存储预算定 |
| `--ancient-k N` | 原型里展开候选池的**调试口** | 不是产品形态，产品应有明确的交互与分页 |
| 三路权重 `0.35/0.25/0.25/0.15` | 离线索引融合初值 | 由人工标注回调得到，样本仅 230 条 |
| 准入词表、`top-5` 标注口径 | 原型检索与评测范围 | 实际作品需更大规模标注与临床复核 |
| 默认路径"零第三方依赖" | 原型卖点（`backend=json` 时完全不加载 driver） | 图谱在线化后必然引入驱动与网络依赖，实际作品须重定部署形态 |
| Neo4j 4.2.1 / 单机 bolt | 本机现有环境 | 实际作品版本、集群与鉴权方式未定 |
| 快照 15–20 MB 入库 | 原型可复现手段 | 实际作品应使用正式数据管线与版本库 |

规格中所有性能与内存数字均为**本机原型实测**，只用于判断"等价是否成立"
与"常驻内存是否下降"，不作为实际作品的性能承诺。

---

## 3. 环境与现状（只读实测）

| 项 | 实测 |
|---|---|
| Neo4j | 4.2.1，`bolt://localhost:7687`，当前 0 节点（空库） |
| 凭据 | `NEO4J_PASSWORD` 已设置；允许 `NEO4J_URI` 覆盖连接串 |
| conda py310 | 有 `py2neo`（可连通）、networkx、pandas、numpy、sentence-transformers |
| uv 在线环境 | Python 3.13，`dependencies = []`，无 neo4j / numpy / networkx |
| `knowledge/` | 1.2 MB：`herb_properties` 875K、`syndromes` 133K、`l1_symptoms` 78K、`safety_rules` 25K、`syndrome_function_map` 16K |
| `.cache/` | 12 MB：`corpus.jsonl` 8.9M、`ancient_index.json` 2.4M |
| 忽略规则 | `.cache/`、`data/`、`.tmp/` 均被 `.gitignore` 忽略；`knowledge/` 已入库 |
| 现有图谱代码 | 无，仅文档中有"后续考虑"备注 |

`.cache/` 被忽略与"数据文件保留可复现"存在冲突，故新建不被忽略的 `graph/`
目录承载入库快照，见 §8。

---

## 4. 范围

**做**

- 把 `knowledge/` 六个 JSON、`corpus.jsonl` 20,989 首方、
  `ancient_index.json` 612 首候选及其带权关系统一建模成图
- 实现与 `Knowledge` / `Corpus` 同接口的 `GraphKnowledge` / `GraphCorpus`
- `run(backend="json"|"graph")` 双后端；`main.py` 提供 `--backend`
- 快照导出、幂等导入、逐字段等价校验、性能与内存对比报告，全部脚本与数据入库
- `agent/rerank.py::rank_ancient` 增加图谱分支：用 `MATCHES` 关系取 top-N，
  填充与现有文件索引路径**完全相同**的 `FormulaCandidate`，其后的
  `check_formula` 安全校验与 `compose` 生成逻辑完全不变

**不做**

- 不改辨证、安全、检索的**算法逻辑**（只换取数来源），不重训模型、不动权重
- 不把规则翻译成图算法 / Cypher 推理
- 不把图谱设为在线默认，不改 83 项既有测试与评测集的默认行为
- 不实现 BM25 的 Cypher 化（Neo4j 4.2 无内置 BM25）
- 不引入图计算框架、不引入第二个数据库

---

## 5. 架构：单进程双后端

```
离线侧（一次性，纯文本变换，无需 GPU）
  knowledge/*.json + .cache/*
        -> export_snapshot.py -> graph/snapshot/*（入库）
        -> import_to_neo4j.py -> Neo4j 4.2.1（完整镜像）

在线侧（同一进程）
  run(backend=...)
     ├─ json  （默认）Knowledge + Corpus，全量加载约 12 MB
     └─ graph （显式）GraphKnowledge + GraphCorpus，Cypher 按需取子图
                    ↓
              verify_equivalence.py 逐字段 diff
```

`pyproject.toml` 加 `neo4j` **一个**依赖；`agent/graph_kb.py` 延迟导入 driver，
`backend="json"` 时完全不加载，断网零依赖的现有行为不丢。
`pipeline.py` 只通过 `kb` / `corpus` 对象调用同名接口，不感知具体类型。

选择单进程双后端而非"图谱路线独立跑在 conda py310 + py2neo"，理由：
同一进程、同一算法、只换数据源，等价性与内存对比才是同条件测量；
`py2neo` 已停止维护，且跨 Python 环境对比会引入无关变量。

---

## 6. 图 Schema

### 6.1 规模（实测估算）

| 类别 | 数量 |
|---|---|
| `Formula` | 20,989（方名实测**全部唯一**） |
| `Source` | 6,089（不同出处文本） |
| `Herb` | 707；药名别名映射 13,516 条 |
| `Atom` | 95 个 L1 症状原子 |
| `Syndrome` | 23 |
| `GuideFormula` | 31 首指南启用汤剂（30 个不同方名） |
| 其余 | `Group`、`RedFlag`、`Lifestyle`、`Document`、`SafetyRule`、`Meta` |
| 节点合计 | 约 2.8 万 |
| `CONTAINS`（方→药） | 145,013（平均 6.9 味/方） |
| `SOURCED_FROM` | 20,989 |
| `MATCHES`（证型→候选） | 2,300 |
| 禁忌关系 | 十八反 15 对、十九畏 9 对、妊娠 2、症状禁忌 24 条 |
| 判据关系 | 约 230 |
| 关系合计 | 约 18 万 |

### 6.2 稳定标识

- `formula_id = sha256(name|source|composition)[:16]`，**不以方名作主键**：
  虽然库内方名唯一，但库中同名方与 `syndromes.json` 指南方组成不一致的
  实测为 19 首中 11 首，方名在跨数据源时不可靠
- `Herb` 用 `herb_properties.json` 的规范名；`Source` 用规范化出处文本哈希，
  并带 `kind`（典籍 / 机构方书 / 药典 / 个人经验方）
- 所有标签统一加 `TCM_` 前缀（如 `:TCM_Formula`），与本机图库中其他数据隔离

### 6.3 核心关系

| 关系 | 属性 / 用途 |
|---|---|
| `Syndrome -[:HAS_CRITERION]-> Atom` | `no`, `tier`(primary/secondary), `alternatives`, `modifiers`, `src` |
| `Syndrome -[:RECOMMENDS]-> GuideFormula` | `evidence`, `strength`, `enabled`, `type` |
| `Formula -[:CONTAINS]-> Herb` | `raw_name`（保留未归一写法） |
| `Formula -[:SOURCED_FROM]-> Source` | 出处与权威度溯源 |
| `Syndrome -[:MATCHES]-> Formula` | `rank`, `sem`, `lex`, `comp`, `auth`, `total`, `reasons[]` —— 佐证检索核心边 |
| `Herb -[:INCOMPATIBLE_WITH / ANTAGONIZES]-> Herb` | 十八反 / 十九畏 |
| `Herb.aliases[]` + 精确索引 | 13,516 条药名归一映射 |

`syndrome_function_map.json` 的 `treatment[]` / `manifestations[]` / `anchors[]`
作为 `Syndrome` 节点属性保存，不单独建节点。

### 6.4 Meta 兜底

`scope`、`lifestyle`、`diagnostic_rule` 文本、`compose` 文案模板等纯配置
以 `Meta` 节点的 `payload` 属性**原样保存 JSON 文本**，保证信息零丢失，
不硬拆成没有查询价值的单属性节点。图谱路线读到的是与原 `Knowledge`
相同的结构，等价性因此容易保证。

---

## 7. Cypher 下推点与边界

**下推**（对应"必要的检索利用 Cypher 提高性能"）：

- **古籍佐证**：`MATCH (s:TCM_Syndrome {id:$sid})-[m:TCM_MATCHES]->(f:TCM_Formula)
  RETURN ... ORDER BY m.rank LIMIT $k`，取代读 2.4 MB 索引再 Python 遍历 100 候选
- **药材归一与禁忌**：`WHERE $name IN h.aliases`，沿禁忌关系一次查出，
  取代内存遍历 13,516 条别名表
- **症状归一**：把 `term_index` / `pattern_index` 的全量内存索引换成 `Atom`
  的 `name` / `colloquial` / `l2_expansions` 的 Cypher 术语匹配
- **辨证**：一次 Cypher 取回该证型全部判据（含 alternatives / modifiers），
  Python 打分逻辑照旧

**不下推**：打分、档位门控、Jaccard、BM25 回退算法仍是 Python。

**BM25 边界**：`GraphCorpus` 实现 `Corpus` 的全部同名方法以保持接口一致；
`search()` 在图谱后端正常路径下**不会被调用**（走 `MATCHES` 关系），
一旦被调用则抛出带说明的 `NotImplementedError`，不静默降级。
BM25 回退路径仅在 JSON 后端支持。

---

## 8. 数据流与可复现三层

| 层 | 内容 | 依赖 |
|---|---|---|
| L0 源 | `knowledge/*.json`（已入库）+ `.cache/*`（可重建，需 conda py310 + GPU） | 仅重新导出时需要 |
| L1 导出 | `export_snapshot.py` 纯标准库 → `graph/snapshot/*.jsonl` + `manifest.json` | 无 GPU、无模型、无驱动 |
| L2 重放 | `import_to_neo4j.py` **只读 L1**，幂等导入 | 仅需 Neo4j 可达 |
| L3 校验 | `verify_equivalence.py` 双后端逐字段 diff + 报告 | 需驱动 |

确定性保证：导出时对所有 dict / set 排序、按 id 排序、不重算浮点（原样搬运）；
`manifest.json` 含 schema 版本与每个源文件的 sha256。
**同一输入两次导出字节完全一致**，由测试锁住。
L2 重放不需要源数据、不需要 GPU、不需要模型缓存，这是"确保可复现"的核心。

`graph/snapshot/` 入库，体积约 15–20 MB；git 仓库会从当前 2.2 MB 明显增大，
这是用户确认接受的代价（"索引文件大小大点没关系"）。

---

## 9. 目录、依赖与凭据

```
graph/
  snapshot/                 节点表 *.jsonl + 边表 *.jsonl + manifest.json（入库）
  export_snapshot.py        L0 -> L1，纯标准库
  import_to_neo4j.py        L1 -> Neo4j，幂等
  verify_equivalence.py     L3，逐字段 diff + 性能/内存对比
  schema.cypher             唯一约束与索引（formula_id / herb.name / atom.id 等）
  query_examples.cypher     原型演示用查询（不计入等价性证明）
  EQUIVALENCE_REPORT.md     L3 输出报告（入库）
  README.md                 重放步骤与环境变量说明
agent/graph_kb.py           GraphKnowledge / GraphCorpus 适配器
agent/rerank.py             rank_ancient 增加图谱分支
agent/pipeline.py           run() 增加 backend 参数
main.py                     --backend json|graph
tests/test_graph_backend.py
pyproject.toml              增加 neo4j 一个依赖
```

**凭据**：密码只从 `NEO4J_PASSWORD` 环境变量读取，URI 默认
`bolt://localhost:7687` 并允许 `NEO4J_URI` 覆盖。
**任何密码、连接串、鉴权信息都不写入文件、日志或报告**。

---

## 10. 等价验收与性能对比

### 10.1 逐字段等价（强等价）

`eval/cases.jsonl` 共 55 例，其中 51 例带 `expected.syndrome`（对应既有
Top-1 51/51）。两个后端各跑一遍，逐例比对：

- `halted`、`red_flags`、`hits`（atom_id / source / confidence）
- 首推证型 `syndrome_id` / `tier` / `score`，以及候选排序
- `recommendations`：方名、kind、composition、source、`safety.action`、
  `disabled_reason`、`rank_reason`
- `advice` 的患者端与医生端文本

浮点用 `1e-6` 容差。`trace` 中仅"使用离线静态索引 / 使用图谱后端"这一类
**后端标记行**做白名单归一化后排除，其余 trace 行必须一致。
**白名单只允许这一项，不得扩充**：出现任何其他差异都视为实现缺陷，须修正
实现而非放宽比对。不允许以"大体差不多"放行；任何差异都写入报告并判定失败。

### 10.2 性能与内存

**前提**：图谱后端不得加载 `knowledge/*.json` 与 `.cache/corpus.jsonl`
（全部经 Cypher 取数），否则"减轻大 JSON 占用"的对比无意义。
两后端在此前提下分别测量常驻内存增量、单次 `run()` 延迟、古籍佐证子步骤耗时，
结果写入 `graph/EQUIVALENCE_REPORT.md`。
**如实记录**：图谱有网络往返，单次延迟可能变慢；重点看常驻内存是否下降，
不美化数字。报告另附 2–3 条"图谱能答、JSON 路线答不出"的 Cypher 示例
（跨证型共推方、按药材反查方、禁忌路径），明确标注为**原型演示，不是等价性证明**。

### 10.3 图谱侧专项

- 快照确定性：两次导出字节一致、不同 `PYTHONHASHSEED` 一致
- 导入幂等：连续导入两次，节点数与关系数不变
- 数据完整性：节点/关系数与 `manifest.json` 声明一致，抽样比对原 JSON 字段

---

## 11. 错误处理

| 情况 | 行为 |
|---|---|
| 图未启动 / 认证失败 / 驱动缺失 / 查询超时 | `--backend graph` **明确报错**并给可操作提示，**不静默切回 JSON**；默认 json 路径完全不受影响 |
| `manifest.json` 源哈希不符 | 拒绝导入，提示重跑 `export_snapshot.py` |
| schema 版本不符 | 拒绝导入 |
| 缺 `NEO4J_PASSWORD` | 报错；错误与日志均不回显密码 |
| 导入重复执行 | 只清 `:TCM_*` 前缀标签内的数据后重建，**不动本机图库中其他数据** |
| `GraphCorpus.search()` 被调用 | 抛 `NotImplementedError` 并说明 BM25 仅 JSON 后端支持 |

---

## 12. 测试与全量回归

新增 `tests/test_graph_backend.py`：

- 快照确定性（含不同 `PYTHONHASHSEED`）、manifest 校验拒绝
- 导入幂等、数据完整性
- 逐字段等价 diff（55 例）
- 默认 `backend="json"` 行为零变化
- 错误路径：图不可达 / 缺凭据 / 版本不符

当 `neo4j` 未安装或图不可达时，图谱相关用例 **skip**，
队友 clone 下来不装依赖、不启图库仍能跑通原有 83 项测试。

全量回归基线须保持：**83 项测试 OK**、评测 Top-1 **51/51**、裕度 **0.207**、
冒烟 **PASS**、校验器 **ERR 0**、既有 `eval/ancient_relevance.jsonl` 230 条
冻结标注不重判。

---

## 13. 成功标准

1. 图谱路线在 55 例评测集上与 JSON 路线**逐字段一致**（后端标记行除外）
2. 默认 JSON 路线全部既有回归不变
3. 快照可从零重放（不需 GPU / 模型 / 源数据），两次导出字节一致
4. 报告如实给出常驻内存与延迟对比，明确图谱是否达成"减轻大 JSON 占用"
5. 迁移脚本、快照、报告全部入库，密码不落盘

---

## 14. 后续阶段（非本轮）

- 图谱承担在线推理主路径：需重新评估驱动依赖、网络延迟、连接池、
  断网降级策略与部署形态；本轮不做
- 增加另一条在线检索路径（按主症 / 组成 / 病种独立召回）并与当前
  严谨辨证论治路径融合，用于继续提升覆盖率（当前索引覆盖 612 首、
  占全库 2.92%）
- 方名实体消歧在跨数据源扩容时仍需注意；当前库内方名唯一，
  但与指南方存在同名异方
- 实际作品的参数、依赖与部署条件按 §2 重新确定

---

## 附录 A · 决策记录

| 轮次 | 问题 | 结论 |
|---|---|---|
| 1 | 迁移目标 | 用户先选"等价复现检索结果"，随后澄清扩展为"JSON 整体迁图 → 图谱上重建等价完整推理路线 → 后续才考虑在线推理" |
| 2 | 可复现口径 | 入库确定性快照（而非只入库脚本、或入库 Neo4j dump） |
| 3 | 等价边界 | 算法尽量复用，必要检索下推 Cypher 提高性能 |
| 4 | 数据范围 | 完整镜像：六个知识文件 + 20,989 方 + 612 候选；典籍与药材节点都要 |
| 5 | 实现形态 | 单进程双后端（uv 加一个 `neo4j` 依赖），默认 json |
| 6–8 | 设计三节 | 范围/原型边界、schema/数据流、验收/错误处理，逐节确认通过 |

用户特别要求："**原型系统中的参数不代表实际作品中的参数**"，已落实为 §2 单列声明。

## 附录 B · 数字核对表

| 数字 | 来源 |
|---|---|
| 20,989 方 / 6,089 出处 / 707 药材 / 13,516 别名 | 本轮只读扫描 `.cache/corpus.jsonl` 与 `herb_properties.json` |
| 145,013 CONTAINS 边 | 平均 6.9 味/方实测累加 |
| 95 原子 / 23 证型 / 31 指南汤剂 / 12 红旗 / 55 评测用例（51 带期望证型） | 本轮只读扫描 `knowledge/*.json` 与 `eval/cases.jsonl` |
| 612 候选 / 2,300 MATCHES 边 / 2.4 MB 索引 | `TOP_N=100` 的 `.cache/ancient_index.json` |
| 83 项测试 / 51/51 / 裕度 0.207 / ERR 0 | 上一轮实施后的回归基线 |
| 19 首同名方中 11 首组成不一致 | 古籍索引规格 §11 实测 |

---

## 附录 C · 实施勘误（2026-11-14，实施后回填）

规格的数字是设计稿的**估算**；以下为实施实测值，以代码与
`graph/snapshot/manifest.json` 为准。设计结论与边界不变。

| 项 | 规格估算 | 实施实测 | 原因 |
|---|---|---|---|
| `GuideFormula` | 31 | **34** | 规格按"启用汤剂"计；实现保留全部汤剂并带 `enabled` 字段 |
| `CONTAINS` 边 | 145,013 | **92,425** | 52,576 条未归一写法多为 `composition_raw` 里混入的说明文字被切分出的噪声，不建占位节点；12 对重复(方,药)由 `MERGE` 去重。丢弃数记入 `manifest.counts` |
| `Herb` 节点 | 707 | **706** | 源数据「谷芽」有两条重复记录，`MERGE` 去重 |
| 判据边 | 约 230 | **184** | 只展开 `alternatives` 中 `atom` 直引；`group` 引用保留在 `Meta.syndromes` 原始 dict 中，算法不受影响 |
| 快照体积 | 15–20 MB | **24 MB** | 每张表逐行 JSON 且 `MATCHES` 边保留功能/组成以便一次查询返回 |
| Neo4j 驱动 | 未指定 | **6.4.1** | 与 4.2.1 服务器存在 bookmark 格式不兼容：同 session 连续自动提交事务会报 `InvalidBookmark`，改为每条语句独立 session 规避 |

**其他实施细化（不改变设计结论）**：

- Neo4j 4.2 不支持关系属性索引（`FOR ()-[r]-() ON (r.prop)` 为 4.3+ 语法），
  已删除 `schema.cypher` 中该条；`MATCHES` 仅 2,300 条、每证型最多 100 条，无需该索引。
- §7 写"症状归一走 Atom 的 Cypher 术语匹配"，实施改为**从 `TCM_Meta` 取回完整
  `l1` 原始 dict，由父类构造 `term_index`**。原因：`normalize.py` 直接遍历
  `kb.term_index` 全量做最长匹配，且 `term_index` 读的是 `l2_matches` 而非
  `l2_expansions`；必须保留完整结构才能逐字复用算法。真正下推的是
  13,516 条药名归一表与 8.9 MB 语料。
- `Meta.payload` 必须**保持原始 JSON 键顺序**，不能 `sort_keys`：
  `compose.py` 按 `documents` 插入顺序生成医生端「判据来源」与 `citations`，
  排序会导致 4 例（C21/C22/C23/C60）逐字段 diff 失败。修正后 55/55 通过。
- `GraphKnowledge.resolve_herb` 初版逐个药名发 Cypher，单次 `run()` 达
  158 次往返 / 约 1400 ms；改为一条 Cypher 批量取回别名映射并惰性缓存后
  约 50 ms，等价性不变。
- 集成测试（真实导入 2.8 万节点）默认 skip，需
  `TCM_GRAPH_INTEGRATION=1` 开启，避免拖慢日常全量回归。

**最终验收**：120 项测试 OK（3 skip）、评测 51/51 与裕度 0.207、冒烟 PASS、
校验器 ERR 0、`55/55` 逐字段等价、默认 `backend="json"` 行为零变化、
230 条冻结标注未变。报告见 `graph/EQUIVALENCE_REPORT.md`。
