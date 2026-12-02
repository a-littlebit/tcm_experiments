# 文档索引

> 本仓库是**旧原型 / 实验仓**；初赛正式项目在 `../tcm_backend/inference`。
> 按用途分层：当前文档（可直接读）→ 实验记录（数据与报告）→ 历史归档（实施记录）→ 资产获取。

## 当前文档

| 文档 | 一句话说明 |
|---|---|
| [`README.md`](../README.md) | 精简入口：项目定位、当前状态、目录结构、原型运行方式、文档导航与资产获取。 |
| [`docs/DEMO.md`](DEMO.md) | 早期（1 病种 / 5 证型 / 50 测试）的演示脚本，按场景组织，保留作历史参考；组会答辩优先用 `MEETING_BRIEF_2026-11-22.md`。 |
| [`docs/PIPELINE_REPORT.md`](PIPELINE_REPORT.md) | 从原始语料到可推理图谱的完整构建路径、召回优化逐轮迭代与理由、图谱 Schema、6 条推理路径及效果测试接口。 |
| [`docs/MEETING_BRIEF_2026-11-22.md`](MEETING_BRIEF_2026-11-22.md) | 组会/答辩技术交底：每条设计取舍附实验数据，后半部分是含特殊分支的可复制演示命令。 |
| [`docs/ISSUE_REGISTER_2026-11-29.md`](ISSUE_REGISTER_2026-11-29.md) | 正式比赛项目与旧原型的已确认问题集中登记册（15 条，逐条带证据；主维护在 `feat/formula-fit-labels` 分支）。 |
| [`docs/TODO_BRIEF_2026-11-29.md`](TODO_BRIEF_2026-11-29.md) | 上下文压缩后的恢复入口：只留「要做什么、定了什么、从哪下手」，含四项待办与执行顺序。 |
| [`docs/MODEL_INVENTORY.md`](MODEL_INVENTORY.md) | 舌象模型总账：各数据源与标签、模型版本清单、关键实测结果及口径说明。 |
| [`docs/PRELIM_RELEASE_STATE.md`](PRELIM_RELEASE_STATE.md) | 初赛发布态：`release/prelim` 的固定提交、bundle 版本演进，以及发布包去掉 `ancient_index`（10 → 9 文件）的收口。 |
| [`docs/LIMITATIONS_AND_ROADMAP.md`](LIMITATIONS_AND_ROADMAP.md) | 误差传播的固有局限与改进路线：逐级收窄推理链中上游误差被下游放大，记录但暂不实施。 |
| [`docs/PULSE_ATOM_MAPPING.md`](PULSE_ATOM_MAPPING.md) | 11 个脉象原子到证型的指南原文映射，标注 `all` / `any` 判据语义与引用证型数。 |
| [`docs/INFERENCE_PROJECT_SYNC_BACKLOG.md`](INFERENCE_PROJECT_SYNC_BACKLOG.md) | 正式推理项目（`tcm_backend/inference`）必须同步的知识层扩充与能力声明待办，按优先级排列。 |
| [`graph/README.md`](../graph/README.md) | 知识图谱后端原型验证说明：凭据走环境变量、三步重放、双后端等价校验与边界声明。 |
| [`eval/e2e/README.md`](../eval/e2e/README.md) | 端到端评测集为什么用构造式生成：A/B/C 三组样本的设计与采样/改写/校验脚本。 |

## 实验记录

不逐条展开，按目录与报告入口查阅：

| 入口 | 内容 |
|---|---|
| [`eval/`](../eval/) | 评测脚本、冻结集与逐轮结果：口语输入、原子抽取、相关性、准入、短清单归因、消融等。 |
| [`graph/EQUIVALENCE_REPORT.md`](../graph/EQUIVALENCE_REPORT.md) | JSON 与 Neo4j 双后端 55/55 例逐字段等价校验，以及堆峰值 / 延迟实测。 |
| [`eval/report.md`](../eval/report.md) | 55 例 gold set × 5 组配置的消融结果主报告。 |
| [`eval/INVERSION_REPORT.md`](../eval/INVERSION_REPORT.md) | 门控与评分一致性审计：208 个候选对、逆序率 3.37%、Top-1 未变。 |
| [`eval/ONLINE_RECALL_REPORT.md`](../eval/ONLINE_RECALL_REPORT.md) | 线上召回形态还原：Agent 写关键词 vs 原句，池口径 98.35%、top20 窗口 92.94%；损失主要来自窗口截断而非写词。 |
| [`eval/RANKING_REPORT.md`](../eval/RANKING_REPORT.md) | 排序：先修三个逻辑 bug（分句冗余、单 term 三次 embed、名称档硬分层），给出 baseline（@20 91.76%），再叠加每词保底名额（@10 85.88%→90.82%）。 |
| [`eval/FOLLOWUP_REPORT.md`](../eval/FOLLOWUP_REPORT.md) | 追问策略效率（只取指南唯一 confirmed 的病例）：need-2 把总追问项数从 8.89 降到 3.62；一次问全 11.48 项、无收益。 |
| [`eval/e2e_report*.md`](../eval/) | 端到端报告及歧义集 / 生成集对照。 |
| [`eval/atom_extracting/`](../eval/atom_extracting/) | 原子标签规范与各轮独立评测结果。 |
| [`eval/COLLOQUIAL_CHANGELOG.md`](../eval/COLLOQUIAL_CHANGELOG.md)、[`eval/RELEVANCE_CHANGELOG.md`](../eval/RELEVANCE_CHANGELOG.md)、[`eval/ADMISSION_AUDIT.md`](../eval/ADMISSION_AUDIT.md)、[`eval/SHORTLIST_ATTRIBUTION.md`](../eval/SHORTLIST_ATTRIBUTION.md) | 专项实验与变更记录，详见各文件内小节。 |

## 历史归档

| 入口 | 内容 |
|---|---|
| [`docs/archive/plans/`](archive/plans/) | 3 份实施计划（2026-11-14 ~ 2026-11-23），原 `docs/plans/`，仅移动位置，内容未删。 |
| [`docs/archive/specs/`](archive/specs/) | 11 份设计文档与决策记录（2026-11-13 ~ 2026-11-23），原 `docs/superpowers/specs/`，仅移动位置，内容未删。 |
| [`docs/archive/README-old.md`](archive/README-old.md) | 原 README 全文，为精简入口而归档；事实、数字与章节均保留，仅同步了指向归档目录的链接。 |

工作记忆按约定保留在 `.workbuddy/memory/`，不随文档归档移动。

## 资产获取

网盘链接见工作区根目录 `ASSET_LINKS.md`，链接待回填。
