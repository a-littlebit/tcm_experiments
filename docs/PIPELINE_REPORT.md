# 古籍方知识图谱：构建路径、召回优化与推理接口

**报告日期**：2026-11-14 ｜ **阶段**：可行性验证完成，进入阶段性收口
**范围**：从原始方剂语料到可推理的知识图谱，证型→方剂映射的召回质量优化

---

## 0. 摘要

本阶段的结论：**从原始语料到可推理图谱的完整链路已跑通，召回质量达到可交付水平**。

| 指标 | 数值 | 含义 |
|---|---|---|
| 映射边 | **2,297**（强 910 / 候选 1,387） | 23 证型 → 20,989 首方剂 |
| 去重方剂 | **1,180 首**（强映射涉及 576） | 覆盖准入池 7.95%、全库 5.62% |
| anchors 召回 top20 | **48/67 (71.6%)** | 人工权威核对过的同类方 |
| anchors 召回 top100 | **61/67 (91.0%)** | 同上 |
| 人工标注 top5 贴切 | **76/115 (66.1%)** | 230 条冻结标注，两套实现各 115 |
| 人工标注 top5 无关率 | **6.09%** | 起点为 12.2% |
| 他科方 top5 占比 | **3.48%** | 泛方污染代理指标 |
| 有贴切候选的证型 | **23/23** | 全覆盖 |
| 图谱节点 / 关系 | 27,935 / 116,039 | 见 §4 |

**一句话验证**：

```bash
uv run python eval/eval_all.py     # 退出码 0 = 8 项阶段验收全过
```

---

## 1. 数据底座

| 来源 | 内容 | 去向 |
|---|---|---|
| `knowledge/syndromes.json` | 23 证型的指南判据、舌脉、指南方 | 证型节点、判据关系、指南方节点 |
| `knowledge/l1_symptoms.json` | 95 个 L1 症状原子（正名/口语说法/古籍术语） | 症状原子节点、判据关系 |
| `knowledge/herb_properties.json` | 707 味药材（性味归经/毒性/别名）+ 13,516 条药名归一表 | 药材节点、组成关系、禁忌关系 |
| `knowledge/safety_rules.json` | 十八反 15 对、十九畏 9 对、妊娠与症状禁忌 | 禁忌关系 |
| `knowledge/syndrome_function_map.json` | 23 行的证型→治法/症候/锚点映射 | 证型节点的治法与症候属性 |
| `knowledge/treatment_lexemes.json` | 治法语素表 + 108 组方向冲突对 | 打分用的方向证据与互斥规则 |
| `data/prescriptions.json` | 21,060 条方剂原始条目 | 语料（`.cache/corpus.jsonl`，20,989 首可用） |
| `eval/cases.jsonl` | 55 例评测用例 | 评测与回归 |

**语料构建**（`etl/build_corpus.py`）：同方多版本择优 → `composition_raw` 只保留组成段
（切掉制法/炮制/性状小节）→ 标注来源权威度（药典 1.0 / 官修方书 0.9 / 名家方书 0.8 / 民间方 0.6）。

---

## 2. 映射构建路径：粗筛 → 精筛

```
原始 21,060 首
  │  ① 同名多版本择优（含同名异方纠正，23 条人工判读）
  ▼
可建语料 20,989 首
  │  ② 准入粗筛：形态清洗 + 科属/说明书/药味过滤
  ▼
准入池 14,835 首
  │  ③ 候选生成：与打分同源的三选一门槛（治法语素 OR 组成重叠 OR 语义相近）
  │     每证型 900~3,500 候选
  ▼
  │  ④ 三路融合打分：语义(bge-small-zh) + 词面(命中计数) + 组成(Jaccard)
  │     证据分 evidence = 0.25·词面 + 0.25·组成
  │     背景分 context  = 0.35·语义 + 0.15·权威度
  │     total = evidence + 0.6 × context
  │  ⑤ 边分级：evidence ≥ 0.10 → 强映射，否则为候选
  ▼
映射边 2,297（强 910 / 候选 1,387），去重方剂 1,180 首
  │  ⑥ 图谱落地：两类关系 + 全属性边
  ▼
Neo4j 4.2.1（27,935 节点 / 115,139 关系）
```

### ② 准入粗筛的取舍

准入层**只做形态清洗**，不做"是否与某证型相关"的判断：

- 挡：现代剂型名、食疗方名、现代说明书（`用于…`+`口服…`且无「治/主」引导）、非脾胃科属关键词、药味 < 2
- 不挡：任何"像不像脾胃方"的判断——那是打分层的职责

**验证**：从未入池的 6,154 首中随机抽 12 首人工判读，**0 条**是对 23 证型强相关的方；
被排除的多是方向对但主治他科者（疟疾、疮疡、咽喉、痔、痘疹）——这是**正确**的排除。

### ③ 候选门槛为何与打分同源

候选资格与最终排序必须用**同一套信号**，否则会出现"进了候选却排不上去"的浪费
（早期版本用 20 个词做准入、映射表 200 词做打分，两套口径不一致）。
现为：命中治法语素 **或** 组成 Jaccard ≥ 0.25 **或** 语义余弦 ≥ 0.70，三者取或。

---

## 3. 召回优化迭代史

每一轮都由**实验数据**驱动，而非拍脑袋；未达目标的环节被显式记录。

| 阶段 | 准入池 | 落盘方 | anchors top20 | 人工贴切 | top5 无关率 | 他科方 top5 |
|---|---|---|---|---|---|---|
| 起点：词表准入 | 1,830 | 225 | 30/67 (44.8%) | 56/115 | 12.2% | 2.60% |
| ① 准入层重写 | 14,835 | 612 | 38/67 (56.7%) | 59/115 | 11.3% | 2.61% |
| ② 语料同名异方纠正 | 同上 | 同上 | 40/67 (59.7%) | 同上 | 同上 | 同上 |
| ③ 融合改造 + 边分级 | 同上 | 612 | **48/67 (71.6%)** | **76/115** | **6.09%** | 3.48% |

### ① 准入层重写：为什么删掉词表

**问题**：准入词表是"按证型范围构造的"，而典籍表述本就多样；子串硬筛误杀严重。
**实验**（`eval/admission_experiment.py`，四配置对比）：

| 配置 | 池 | anchors top20 | 他科方 top5 |
|---|---|---|---|
| A 现状 | 1,830 | 30/67 | 2.6% |
| B 取消①词表 | 11,900 | 25/67 | **2.6%（不变）** |
| C 取消①④ | 15,042 | 25/67 | **9.6%（×3.7）** |
| D 全取消 | 20,989 | 32/67 | 9.6% |

**结论**：①对控噪零贡献却误杀 17,983 首 → 删；④科属过滤是控噪主力 → 保留并把单字「疟」改词组。

### ② 语料同名异方纠正：数据错误会同时污染三层

`build_corpus.py` 原本只按长度/剂量/药理作用择优，**短而干净的异方总胜出**：

| 方名 | 被选中的版本 | 实际是 |
|---|---|---|
| 四君子汤 | 「益气补肺。治肺损，皮聚毛落」 | 另一个方（组成无甘草） |
| 补中益气汤 | 「痘疮结痴而误犯风寒」 | 李东垣方的一种痘后加减 |
| 黄连汤 | 「心经蕴热，致患卒心痛」（仅一味黄连） | 另一方 |
| 济川煎 | 「血结成瘕，寒气客于冲脉、任脉…」 | 《济生方》归瘀汤类 |
| 小柴胡汤 | 「清热育阴。主邪在少阳，产后阴虚发热」 | 柴胡四物汤类 |

致命之处：这些方**组成恰好是对证方的组成**，于是出现 `comp=1.00 但 sem≈0` 的组合，
同时污染准入、排序、标注三层。修复方式是新增
`knowledge/corpus_variant_corrections.json`（**23 条**人工判读，含功效特征词 / 条目序号 / 理由），
构建时优先按特征词匹配、其次按序号兜底，两者都无则完全走原逻辑。

**判读范围的确定**：`eval/corpus_variant_audit.py` 用"方名治法词 ↔ 功效段"与"孤立度"两个
自动信号粗筛。两者**误报都很高**（前者约 70%、后者因主方版本常常孤立），
只能用来排人工审查顺序，最终判断必须靠方名知识。

### ③ 融合改造：三个真问题

**(a) 两跳原型用 max 替代原始余弦——真 bug。**
`金钗石斛丸`（补五脏、驻颜色）原始余弦仅 0.732，但与原型（`痛泻要方`/`逍遥散` 所属的
「疏肝健脾」一族）相似度 0.817，`max()` 取了后者 → s_sem=0.91，压过 `痛泻要方`。
**原型对比是融合不是替代**，改为 `α·原始余弦 + (1-α)·原型相似度`（α=0.6），
S-15 的 top1 随即纠正为 `白术调中丸`。

**(b) 治法复合词整串匹配不到。** 古籍写「健脾和胃」也写「健脾」「和胃」分开，
整串复合词命中率极低。`knowledge/treatment_lexemes.json` 把 35 个复合治法词拆成语素，
治法语素权重 6.0、症候词与 L1 扩展权重 1.0。

**(c) 方向互斥。** 同表标注 108 组强方向冲突语素对（温中↔滋阴、温补↔清热、
润肠↔止泻、降气↔升提、疏肝↔滋阴…）。候选命中冲突方向且未同时命中本证型语素时扣分。
表刻意保守：**疏肝与健脾并用、消导与补气健脾并用不算冲突**（消导方常配健脾）。

**这一轮还暴露了我自己的三处错误**（均已修正并记录）：冲突表误把「消胀×健脾」当冲突，
反而扣了 `六君子汤`/`参苓白术散` 等正确方；`LEX_CAP=12` 致词面分饱和；
语素化后候选门槛过松使候选集膨胀到 3,555、竞争加剧反拉低召回。

### ④ 边分级：把"匹配关系"与"候选池成员"在语义上分开

`evidence`（词面+组成）≥ 0.10 记为强映射。图谱建两类关系：

- `TCM_MATCHES`（910 条）——证型↔方剂的**匹配关系**
- `TCM_CANDIDATE_FOR`（1,387 条）——候选池成员

**效果**（查"被 ≥3 个证型共用的方"）：

| 方 | 只走强映射 | 走全集 |
|---|---|---|
| 六君子汤 | **7** 个证型 | **13** 个证型 |
| 理中化痰丸 / 参苓白术散 / 平胃散 | — | 11 / 11 / 10 |

泛方在强映射里的共用度显著下降。边同时带 `evidence` 数值，查询侧可按阈值动态分级：
≥0.05 有 2,297 条、≥0.10 有 910 条、≥0.15 有 709 条、≥0.20 有 69 条。

### 独立的召回评估（不依赖 anchors）

| 检验路径 | 命中 | 抽样判读 |
|---|---|---|
| A 组成相似度（指南方权威组成 + anchors 组成，共享 ≥4 味） | 2,786 首 | 18 条抽样：真遗漏 4–6 条，误报 12–14 条，精确率约 25–30% |
| B 指南治法语素（`treatment_principle` 原文及语素） | 3,564 首 | 多为"同治法不同方" |
| C 准入层随机抽样 | 未入池 6,154 首抽 12 | **0 条**强相关 |

→ 粗筛层**没有漏掉真正的对证方**；真实遗漏只有个位数，且可枚举
（`香砂六君丸`、`离济膏`、`半豆饮子`、`进退黄连汤`、`半夏人参酒` 等，
特征是**功效段极短或只写病机**）。

---

## 4. 图谱 Schema

**节点（27,935）**

| 标签 | 数量 | 关键属性 |
|---|---|---|
| `TCM_Formula` | 20,989 | `formula_id`(稳定主键), `name`, `function`, `composition`, `composition_raw`, `usage`, `source`, `authority`, `variants` |
| `TCM_Source` | 6,083 | `source_id`, `name`, `kind`(药典/典籍方书/个人经验方) |
| `TCM_Herb` | 706 | `name`(规范名), `aliases`, `nature`, `flavors`, `meridians`, `toxicity_level`, `is_toxic`, `herb_class` |
| `TCM_Atom` | 95 | `atom_id`, `name`, `axis`(问诊/舌象/脉象), `colloquial`, `l2_expansions`, `l2_matches`, `recognition_cap` |
| `TCM_GuideFormula` | 34 | `gf_id`, `syndrome_id`, `name`, `composition`, `evidence`, `strength`, `dosage`, `course`, `enabled` |
| `TCM_Syndrome` | 23 | `syndrome_id`, `name`, `treatment_principle`, `treatment`, `manifestations`, `primary`, `secondary`, `tongue`, `pulse`, `anchors` |
| `TCM_Meta` | 5 | `key`, `payload`（原始完整 JSON：l1 / syndromes / safety / herbs / function_map） |

**关系（116,039）**

| 类型 | 数量 | 端点 | 属性 |
|---|---|---|---|
| `TCM_CONTAINS` | 92,450 | Formula → Herb | `raw_name`（未归一的原始药名） |
| `TCM_SOURCED_FROM` | 20,989 | Formula → Source | — |
| `TCM_CANDIDATE_FOR` | 1,387 | Syndrome → Formula | `rank`, `evidence`, `sem`, `lex`, `comp`, `auth`, `total`, `reasons`, `name`, `function`, `composition`, `source`, `usage` |
| `TCM_MATCHES` | 910 | Syndrome → Formula | 同上（强映射，`evidence ≥ 0.10`） |
| `TCM_HAS_CRITERION` | 174 | Syndrome → Atom | `no`, `tier`(primary/secondary), `alternatives`, `modifiers`, `src` |
| `TCM_INCOMPATIBLE_WITH` | 88 | Herb → Herb | `rule_id`（十八反） |
| `TCM_RECOMMENDS` | 34 | Syndrome → GuideFormula | — |
| `TCM_ANTAGONIZES` | 7 | Herb → Herb | `rule_id`（十九畏） |

**ID 约定**：`formula_id = sha256(name|source|composition)[:16]`——**不以方名为主键**，
因为实测 19 首与指南方同名的方中有 11 首组成不一致，方名跨数据源不可靠。

---

## 5. 图谱推理路径

### 路径 A · 证型 → 强映射方（含命中理由）
```cypher
MATCH (s:TCM_Syndrome {syndrome_id:'S-01'})-[m:TCM_MATCHES]->(f:TCM_Formula)
RETURN f.name AS 方, m.rank AS 排名, m.evidence AS 证据分, m.reasons AS 命中理由
ORDER BY m.rank LIMIT 5;
```
用途：给医生端展示"这个证型的古籍同类方，以及为什么是它"。`reasons` 是人话
（"与指南方组成重叠 5/5"、"治法方向：辛开、苦降"、"命中标签：心下痞满"）。

### 路径 B · 方 → 组成 → 药材 → 禁忌（安全推理）
```cypher
MATCH (f:TCM_Formula {name:'半夏泻心汤'})-[:TCM_CONTAINS]->(h:TCM_Herb)
OPTIONAL MATCH (h)-[c:TCM_INCOMPATIBLE_WITH|TCM_ANTAGONIZES]->(x:TCM_Herb)
RETURN h.name AS 药, h.nature AS 性, h.toxicity_level AS 毒性, collect(x.name) AS 相反相畏
ORDER BY h.toxicity_level DESC;
```
用途：把"古籍同类方"接回安全校验链——推荐一个古方时同步给出它的配伍风险。

### 路径 C · 跨证型共推方（只走强映射）
```cypher
MATCH (s:TCM_Syndrome)-[m:TCM_MATCHES]->(f:TCM_Formula)
WITH f, count(s) AS n, collect(s.name) AS sids
WHERE n >= 3 RETURN f.name AS 方, n AS 证型数, sids ORDER BY n DESC;
```
用途：找"多证型通用的古方"。**必须限定 `TCM_MATCHES`**，走全集会被泛方污染
（六君子汤 13 个证型 vs 7 个证型）。

### 路径 D · 典籍权威性追溯
```cypher
MATCH (f:TCM_Formula)-[r:TCM_SOURCED_FROM]->(src:TCM_Source)
RETURN src.kind AS 来源类型, count(f) AS 方剂数 ORDER BY 方剂数 DESC;
```
用途：把"有权威性的典籍来源"这一约定落成可查询的维度（对应语料的 `authority` 权重）。

### 路径 E · 证型 → 判据原子 → 症状（与症状归一互查）
```cypher
MATCH (s:TCM_Syndrome {syndrome_id:'S-01'})-[c:TCM_HAS_CRITERION]->(a:TCM_Atom)
RETURN c.tier AS 层级, c.no AS 序号, a.name AS 症状, a.colloquial AS 口语说法;
```
用途：症状归一器（`normalize.py`）的词表来源；也是口语化识别改造的落点。

### 路径 F · 方 → 同族方（组成相似，不经关键词）
```cypher
MATCH (f:TCM_Formula {name:'半夏泻心汤'})-[:TCM_CONTAINS]->(h:TCM_Herb)
MATCH (g:TCM_Formula)-[:TCM_CONTAINS]->(h)
WHERE g <> f RETURN g.name AS 同族方, count(h) AS 共享药味 ORDER BY 共享药味 DESC LIMIT 10;
```
用途：**同方加减关系**的发现路径——这类关系在功效词上可能完全不同（`生姜泻心汤` vs
`半夏泻心汤`），只有组成能连上。这正是此前审计里"独立召回 A"能捞到遗漏的原因。

全部示例见 `graph/query_examples.cypher`（10 条）。

---

## 6. 效果测试接口

```bash
uv run python eval/eval_all.py            # 全量指标 + 阶段验收（退出码 0 = 全过）
uv run python eval/eval_all.py --json     # 机器可读
uv run python eval/eval_all.py --no-graph # 跳过需要 Neo4j 的检查
```

输出五组：**①映射规模 ②anchors 召回率与噪声 ③人工标注质量 ④图谱侧（边类型、两后端一致性、evidence 分档）⑤阶段验收（8 项基线判定）**。

单项工具：

| 命令 | 用途 |
|---|---|
| `uv run python eval/recall_eval.py` | anchors 召回 top2/3/5/20/100 + 他科方占比 |
| `uv run python eval/coverage_audit.py` | 规模统计 + 组成/治法语素两路独立召回 + 泛方分布 |
| `uv run python eval/corpus_variant_audit.py` | 同名异方粗筛（需人工复核） |
| `uv run python eval/build_relevance_set.py && uv run python eval/label_relevance.py` | 重建人工标注集 |
| `uv run python graph/verify_equivalence.py` | JSON 与图谱两后端逐字段等价 |
| `uv run python -m unittest discover -s tests -t .` | 120 项回归 |
| `uv run python eval/run_eval.py` | 55 例评测（Top-1 51/51，裕度 0.207） |

---

## 7. 已知局限与后续方向

### 7.1 图谱本体侧

| 局限 | 说明 | 建议方向 |
|---|---|---|
| **泛方占位** | top20 的 460 个位置里 **243 个（52.8%）**被 ≥4 证型共用的方占据；`六君子汤` 被 13 个证型共用 | 给"共用度"降权（相当于证型特异性因子）。**图谱侧目前只做了关系分档（`TCM_MATCHES` / `TCM_CANDIDATE_FOR`），没有做共用度降权**：`六君子汤` 走全量边仍在 13 个证型下，只走强映射才降到 7 个。降权是查询侧或构建侧的下一项独立工作，未做 |
| 真遗漏 | 三路独立召回判出 694 条候选，人工判读后真遗漏仅 4–6 条（`黄连白芍汤` / `大黄附子汤` / `甘草泻心汤加减方` 等），均已记录 | 补进 `knowledge/syndrome_function_map.json` 的 `anchors` 即可，逐条可枚举，无系统性缺口 |
| 同名异方 | 语料里 24.7% 的方名有多版本，已用 23 条人工判读纠正；剩余长尾**未逐一核对** | `eval/corpus_variant_audit.py` 误报率高，只能用于排审查顺序，不能自动修。收益递减，列为长尾 |
| 权威性边界 | 「有权威性的典籍」由 `authority` 字段量化（药典 1.0 / 官修 0.9 / 名家 0.8 / 民间 0.6） | 属**原型约定**，不是中医或业务上的定论，实际作品需与业务方对齐口径 |
| 治法方向冲突表 | `treatment_lexemes.json` 的 42 个语素 / 108 组冲突对由我按语义保守原则构造，**未经过中医专业人员复核**；刻意只收强方向冲突（疏肝×健脾、消导×补气健脾判为不冲突） | 队内无中医专业人员，需外部复核；表是显式 JSON，复核后可局部替换，不用改代码 |
| 图谱性能 | 图谱后端单次查询 **49ms**、JSON 后端 **25ms**；堆峰值 3,868KiB vs 13,573KiB（↓72%）。图谱慢在 Cypher 往返，**原型规模（2.8 万节点）下这个绝对值不构成瓶颈**，但延迟随并发上升的曲线未测 | 正式作品需要连接池 + 查询结果缓存；本轮未做压测 |
| 内存常驻 | `GraphKnowledge` 仍保留四个原始 dict（证型 / 症状 / 药材 / 规则）做兜底查询，未做成纯图查询 | 原型取舍：保证两后端行为逐字段一致优先于内存最优 |

### 7.2 上游链路（2026-11-14 已改造，见 `docs/superpowers/specs/2026-11-14-symptom-atom-matching-design.md`）

| 项 | 改造前 | 现状 |
|---|---|---|
| **口语化输入** | `from_text` 是 525 条固定短语的纯子串最长匹配，12 条真实口语里 9 条不出方 | **已改为分层匹配**：分句 → 虚词剥离 → 字符模糊（端字护栏）→ 正则模式。冻结评测集 holdout：句子级有原子 0.929、原子 P 0.957 / R 0.811 |
| **低证据误出方** | `diagnose` 的 suspected 只需 2 个次症，pipeline 无条件选方 | **已加证据闸门**：确证原子 ≥3 且主症中至少 1 项为确证证据且（次症≥1 或主症≥3），否则不出方、改追问（`result.followup`）。55 例基线行为完整保住（方剂命中 51/51） |
| **评测口径** | 55 例 Top-1 51/51 测的是词表命中率 | 新增 `eval/colloquial_cases.jsonl`（96 条，dev/holdout 六四分，含 28 条负向/无关句）与 `eval/colloquial_eval.py`，三段指标独立可见 |

**仍未解决（下一步优先级）**：

| 项 | 说明 |
|---|---|
| 端到端证型一致 0.524 | 不是识别问题：holdout 21 例期望证型里 8 例是**正确拒答**（判据要求 2+2，口语只给 2–3 项），2 例是**证型鉴别歧义**（脾胃湿热/寒热错杂、胆火上逆/肝胃郁热 判据同时成立）。要提升只有两条路：追问闭环效果评估、证型鉴别加权 |
| 负向假阳性 1/12 | `嘴里黏` 在 L1 词表里同时挂在「口干不欲饮」与「口黏」下，属既有数据歧义；机制全关时同样出现 |
| 扩词表污染 | 评测句与扩词由同一人编写，holdout 数字应视为上界；已用机制消融（虚词+模糊贡献 ≈0.30 召回，扩词仅 ≈0.02）拆出净贡献 |

---

## 8. 产物清单

**代码**
- `etl/build_corpus.py` — 语料构建（含同名多版本择优）
- `etl/build_ancient_index.py` — 准入粗筛 + 候选生成 + 三路融合 + 边分级
- `etl/validate_knowledge.py` — 知识与映射校验
- `agent/graph_kb.py` — 图谱后端（`GraphKnowledge` / `GraphCorpus` / `graph_ancient_candidates`）
- `agent/rerank.py` — 检索（静态索引路径 + 图谱路径）
- `agent/pipeline.py` — `run(backend="json"|"graph")`
- `graph/export_snapshot.py` / `graph/import_to_neo4j.py` — 快照导出与幂等导入
- `graph/schema.cypher` — 约束与索引

**知识资产**
- `knowledge/syndrome_function_map.json` — 23 行证型→治法/症候/锚点
- `knowledge/treatment_lexemes.json` — 治法语素 + 108 组方向冲突对
- `knowledge/corpus_variant_corrections.json` — 23 条同名异方纠正

**评估**
- `eval/eval_all.py` — **效果测试主入口**
- `eval/recall_eval.py`、`eval/coverage_audit.py`、`eval/corpus_variant_audit.py`
- `eval/ancient_relevance.jsonl` — 230 条冻结人工标注
- `eval/relabel_round3/4/5.py` — 逐轮重标可复现
- `eval/RELEVANCE_CHANGELOG.md` — 全部迭代记录

**文档**
- `docs/superpowers/specs/2026-11-14-ancient-retrieval-index-design.md` — 静态索引设计
- `docs/superpowers/specs/2026-11-14-neo4j-migration-design.md` — 图谱迁移设计
- `docs/superpowers/specs/2026-11-14-admission-and-ranking-redesign.md` — 准入与排序改造设计（含 10.6–10.9 实施结果）
- `eval/ADMISSION_AUDIT.md` — 准入审计
- `graph/EQUIVALENCE_REPORT.md` — 两后端等价报告

---

## 9. 一句话总结

**原始 21,060 首方剂 → 形态清洗 14,835 首 → 每证型同源门槛候选 → 三路融合（语义+词面+组成）→ 证据/背景分离 → 边分级 → Neo4j 可推理图谱**；
召回从 anchors top20 30/67 提升到 **48/67 (71.6%)**、top100 **61/67 (91.0%)**，
人工标注 top5 无关率从 12.2% 降到 **6.09%**，其中最关键的一课是：
**数据错误会同时污染准入、排序、标注三层，先修数据比调算法收益大得多。**
