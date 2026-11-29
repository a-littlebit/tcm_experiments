# 正式推理项目同步待办

> **2026-11-29 补充**：本文件只覆盖「同步」类待办。完整的问题登记（含架构级、产品级、
> 旧原型侧）见 [`ISSUE_REGISTER_2026-11-29.md`](ISSUE_REGISTER_2026-11-29.md)，
> 其中有两条本文件缺的要紧项：**A6 新标注对线上零影响**、**A7 中成药 Ⅰ 级证据被关闭**。
>
> 另有一份独立视角的问题清单：`../tcm_backend/inference/docs/agent-feedback-2026-11-24.md`
> ——2026-11-24 首个跑通会话里 Agent 自己的 12 条改进建议（主诉、阴性症状、召回质量、
> 原子粒度、工具返回值透明度等），其中 #4 阴性症状即本文件未列的 `exclude` 缺失。

> 记录时间：2026-11-26
> 适用仓库：`D:\workspace\src\tcm_backend\inference`
> 背景：原型 `tcm` 已完成知识层扩充、典籍方强适配重标注、索引与图谱重构。
> 正式项目尚未跟进。本文件按优先级列出必须同步的事项，供决赛前按顺序处理。

## 0. 前置事实

- 原型当前分支：`feat/formula-fit-labels`
- 旧强映射数据（1,112 条算法自证 + 1,485 条候选）在 `master` 的 `8825dcd`，可恢复
- 原型图谱现状：`TCM_MATCHES` 265 条（标注驱动）、`TCM_CANDIDATE_FOR` **0 条**（已清理）
- 正式项目当前 bundle：`2026.11.23.1`（102 原子 / 23 证型），看不到任何新数据

## 1. 知识层扩充未同步

- 原型已新增 10 个国标原子（L1-S070~S079）、3 个国标证型（S-24/25/26），
  证型总数 23 → 26，原子 102 → 112
- 正式项目的离线 import 会带入新数据，但**文案与能力声明仍是旧口径**：
  - `docs/offline.md:13` 写「23 个证型」
  - `src/tcm_inference/domain/pulse_map.py:12` 写「现有 23 个证型」
- 需同步这些描述，并核对前端 catalog / capabilities 接口是否也写死 23

## 2. bundle 定位错置（架构问题）

- **设计意图**：bundle 是离线构建输入，bootstrap 用它建 Neo4j 图谱
- **现状**：`tcm_api/container.py:48` 生产装配仍 `AncientRetriever(load_bundle(...))`，
  线上直接依赖 bundle
- 生产链路实际是混合的：知识走 `Neo4jRepository` ✓，古籍走 bundle ✗
- 线上真正读 bundle 的只有 `manifest.json` / `index/ancient_index.json` /
  `corpus/corpus.jsonl`；8 个 knowledge 文件只用于离线导入
- 但 `load_bundle()` 启动时会校验全部 10 个 REQUIRED 文件，所以整包仍是硬依赖
- **修法**：AncientRetriever 改查图谱；移除 container 里的 `load_bundle()`

## 3. 典籍标注结果未同步

- 原型新增 `knowledge/syndrome_formula_fit.json`（首推 31 / 可用 234）
- 原型新增 `.cache/fit_index.json`：每条边只有
  `syndrome_id / formula_id / fit_tier / why / confirmed_by`
- 原型图谱边已去掉全部粗筛字段（rank/sem/lex/comp/total/reasons/strong/方剂属性）
- 正式项目需同步：
  - `etl/snapshot.py` 从 fit_index 造 matches 边，不再从 `index.candidates` 按 strong 拆
  - `etl/import_graph.py` 的 Cypher 改为 SET `fit_tier / why / confirmed_by`
  - bundle 的 REQUIRED 加入 `knowledge/syndrome_formula_fit.json`

## 4. 线上取数逻辑未同步

- `AncientRetriever._mapped()` 仍按 `candidates[:MAPPED_LIMIT]`（15 条）取，
  **不看 strong、不看档位**——标注对推荐零影响
- 需改为：首推 → 可用 排序，输出带 `fit_tier`，展示理由用 `why`
- 注意数据现实：17/26 证型首推为 0，S-24 只有 1 条标注方；
  **首推不能当硬门槛**，只能当排序权重
- 正式项目 `retrieval/ancient.py` docstring 写「取前 12 条」但常量是 15，顺手统一

## 5. 语义路仍离不开 corpus

- `artifacts/vectors.manifest.json` 只有 bundle_version / corpus_sha256 / model / dim /
  count / dtype / normalize，**没有 formula_id 映射**
- 语义路靠「向量行序 ↔ corpus.jsonl 行序」对应，所以必须在线读 corpus
- 若要去 bundle：bootstrap 建向量时把行序 → formula_id 写进 manifest，
  语义路命中后查图谱 Formula 节点取 function/composition

## 6. 剂量字段口径

- 原型为 45 条指南方新增 `dose` 归一对象：
  `{per_herb, administration, course, completeness, ref}`
- 原字段 `dosage`（WFCMS-FD，煎服法）与 `composition_dose`（其他指南，逐味剂量）并存，
  消费方只读其中一个会漏另一批
- 正式项目展示/出方若读 `dosage`，CG/GERD/IBS 的 25 条逐味剂量会显示空

## 7. 中成药策略冲突（标注标准疏漏，需修）

- 产品立场：不输出中成药（安全校验依赖逐味组成，中成药无组成数据）
- **但 v2 标注标准漏了这条规则**：`eval/FIT_STANDARD.md` 的「他科」列表只有
  骨科/妇科/心血管/眼科/外科/传染病，没有现代中成药。2026-11-14 的原标注标准
  曾有「无关：……或现代中成药」，重写 v2 时丢了。
- 检索层本来会挡中成药（剂型后缀 + 功效「用于」+ 用法「口服」且无「治/主」引导词），
  **但 anchors 豁免贯穿全部清洗关卡**。左金丸、附子理中丸、四神丸、麻仁润肠丸
  都是某些证型的 anchor，因此进入候选池并被标为强适配。
- 实测：265 条强适配里有 **10 条《中国药典》出处**，其中 2 条是首推：
  - S-06 左金丸（首推）、S-17 四神丸（首推）
  - S-01/S-10/S-25/S-26 左金丸，S-05/S-17/S-24 附子理中丸，S-20 麻仁润肠丸
- **修法的代价**：若把现代中成药加进标注标准重标，**S-24 会变成 0 条标注方**
  （它唯一的可用就是附子理中丸），S-06/S-17 会各失去唯一首推。
  需先决定这些证型是"宁可空着"还是"国标不载方时允许项目选配中成药并标注清楚"。

## 8. 测试与评测回归

- 正式项目 `tests/test_ancient_retrieval.py` 等依赖旧的边字段（reasons/total/strong）
- 改完后必须重跑：
  - 正式项目的 55 例评测（当前基线 51/51、裕度 .192）
  - `eval/run_eval.py`、`test_graph_import`、`test_api_*`
- 原型侧改动的测试约束已更新（图后端与 JSON 后端证型必须一致，古籍方允许不同）

## 9. 标注复核状态

- 全量 780 条复检表：`eval/fit_full_review_sheet.md`
- 全部为 agent 预标，`confirmed_by` 全是 null
- 专业人员复核后：改 `eval/fit_full_judged.jsonl` → 重跑 `derive_fit_tiers.py` →
  `build_fit_knowledge.py` → `build_fit_index.py` → 重导 bundle + bootstrap
- **标注未定稿前不要冻结线上逻辑**，保留调整空间

## 建议执行顺序

```
① 重导 bundle + bootstrap（先让正式项目看到 26 证型和新图谱）
② 同步 snapshot / import_graph 字段（fit_tier / why）
③ 改 AncientRetriever 取数（首推优先，档位透出）
④ 改 dose 归一消费
⑤ 重跑评测与测试
⑥ 去 bundle 依赖（ AncientRetriever 改查图谱 + 向量加 id 映射）
⑦ 人工复核回填 confirmed_by 后重导一次
```

①~③ 是决赛前必须；⑥ 可视时间取舍。
