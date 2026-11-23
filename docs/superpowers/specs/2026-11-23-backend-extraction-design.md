# 比赛后端抽取与重构设计（inference + tongue）

日期：2026-11-23
状态：待评审
原型：`D:/workspace/src/tcm`（主推理）、`D:/workspace/src/tongue-train`（舌象）
目标：`D:/workspace/src/tcm_backend/{inference,tongue}`，两个独立仓库

## 0. 摘要

把原型的主干离线/在线流程抽成两个可独立部署的项目：

- **inference**：CPU、2C2G 云服务器。Neo4j 作为唯一知识后端，ONNX 版 bge 做语义检索，LangChain 只负责 LLM 与向量接口。
- **tongue**：本地/GPU 机器。只做舌象推理，输出契约化 payload，由前端转交 inference。

两个项目**不直接交互**：tongue 只通过 CLI 输出 JSON（文件或 stdout），由前端把它作为
`submit_tongue` 的入参传给 inference；两服务之间没有 HTTP 调用。

两条设计原则贯穿全文：

1. **资源分离但不引入过渡复杂度**：重依赖（torch/GPU）只在 tongue；inference 单进程、无消息队列、无 Redis、向量在内存，一条 `bootstrap` 命令完成建库。
2. **推理是可替换的模块**：通过不可变结果快照与版本字段，与用户、病历、疗效回溯等模块解耦；后续集成发生在 API 层，不侵入推理内部。

## 1. 已确认决策

| # | 决策 | 结论 |
|---|---|---|
| 1 | 图谱后端 | Neo4j，离线/在线均通过配置连接 |
| 2 | Embedding | LangChain `Embeddings` 接口；默认本地 bge-small，**ONNX Runtime 实现（不装 torch）**；离线产物带 manifest，在线按配置匹配 |
| 3 | 能力范围 | 古籍语义佐证 + Fusion 判定 + LLM 原子识别保留；**患者端 LLM 改写去掉**（由上层 Agent 生成） |
| 4 | 接口预留 | 只做 service 层 + Pydantic DTO，不引 FastAPI |
| 5 | 仓库形态 | 两个独立仓库，位于 `tcm_backend/` |
| 6 | 舌象范围 | 只迁推理 |
| 7 | 会话状态 | 只设计数据结构；存储留给上层 AgentState checkpointer；每步校验状态后执行并更新 |
| 8 | Python | inference 用 3.12 + uv；tongue 复用现有 py310，不重装 torch |
| 9 | 离线职责 | 新项目**不产出知识**；原型产出发布包，新项目只做导图、建向量、校验 |

## 2. 目标与非目标

**目标**

- 新环境从零到可推理 ≤ 10 分钟：拷入发布包 → `bootstrap`（导图 + 建向量 + 校验）
- 运行期零知识文件读取：结构、词表、判据全部来自 Neo4j
- 推理步骤可独立调用，为 LangChain tools 留边界
- 55 例 gold 复现原型指标：Top-1 51/51、档位 51/52、配对 2/2

**非目标（本轮）**

- FastAPI 路由、鉴权、限流
- Agent 编排与工具注册
- 用户、病历、疗效回溯模块
- 训练与数据清洗（留在原型仓库）

## 3. 仓库与目录

```
tcm_backend/
├── inference/                     # 独立 git，py3.12 + uv
│   ├── pyproject.toml / uv.lock
│   ├── .env.example
│   ├── src/tcm_inference/
│   │   ├── config.py              Settings（环境变量）
│   │   ├── domain/                Atom/Evidence/State/Result（纯数据）
│   │   ├── graph/                 repository 协议 + Neo4j 实现 + Cypher
│   │   ├── text/                  四层匹配、短清单（BM25 + 语义）
│   │   ├── retrieval/             Embeddings(ONNX)、向量库、古籍召回
│   │   ├── steps/                 ingest/normalize/diagnose/followup/formulas/ancient
│   │   ├── llm/                   ChatModel、结构化原子、fusion 判定
│   │   ├── safety.py
│   │   ├── service.py             按目标步骤推进（唯一入口）
│   │   └── cli.py                 调试入口 + bootstrap
│   ├── etl/                       import_graph / build_vectors / verify
│   ├── bundle/                    发布包挂载点（.gitignore，不入库）
│   ├── tests/
│   └── docs/                      架构、离线部署、取舍
└── tongue/                        # 独立 git，复用 py310
    ├── requirements.in / requirements.lock
    ├── src/tcm_tongue/            model / predictor / quality / thresholds / cli
    ├── models/                    README + sha256（权重不进 git）
    ├── contracts/tongue_atoms.v1.json
    └── tests/
```

## 4. 离线：发布包格式 → 三步构建

发布包**不进任何仓库**（两边 `.gitignore` 掉 `bundle/`）。原型负责随时产出，新项目只负责消费。
包格式是两边唯一的版本化契约，改动必须升 `schema_version`。

### 4.1 目录结构

```
bundle/
├── manifest.json
├── knowledge/
│   ├── l1_symptoms.json              # 原子表（含 expansion / pattern 定义位）
│   ├── syndromes.json                # 证型、判据、指南方
│   ├── herb_properties.json          # 药材属性、别名、禁忌
│   ├── safety_rules.json             # 十八反/十九畏/妊娠等
│   ├── colloquial_expansions.json    # 口语扩词（运行期必需）
│   ├── symptom_patterns.json         # 16 条修饰正则（运行期必需）
│   ├── syndrome_function_map.json    # 证型→功效/锚点
│   └── treatment_lexemes.json        # 治法词表（语义召回扩写）
├── corpus/
│   └── corpus.jsonl                  # 已清洗语料（约 8.9MB）
└── index/
    └── ancient_index.json            # 已构建检索索引（约 2.6MB）
```

`corpus_variant_corrections.json`、`pending/` 等只在原型 ETL 使用，不进包。

### 4.2 manifest.json（契约本体）

```json
{
  "schema_version": "tcm_bundle.v1",
  "bundle_version": "2026.11.23.1",
  "created_at": "2026-11-23T15:40:00+08:00",
  "producer": {"project": "tcm", "commit": "1b1665b", "python": "3.13"},
  "counts": {"atoms": 102, "syndromes": 23, "formulas": 20989, "corpus_docs": 20989},
  "recommended_embedding": {"model": "BAAI/bge-small-zh-v1.5", "dim": 512, "normalize": true},
  "files": [
    {"path": "knowledge/l1_symptoms.json", "bytes": 84992, "sha256": "…"},
    {"path": "corpus/corpus.jsonl", "bytes": 9318400, "sha256": "…"}
  ]
}
```

约束：

- `schema_version` 只接受 `tcm_bundle.v1`，其他版本直接拒绝（不猜兼容）
- `bundle_version` 用 `YYYY.MM.DD.N`，只增不改；同一版本内容变了必须换版本号
- `files` 必须覆盖**包内每个文件**，`sha256` 与 `bytes` 都要对；缺一个即视为包损坏
- 导图时把 `bundle_version` 写进 `TCM_Meta`，`bootstrap` 靠它判断是否需要重导

### 4.3 原型侧：随时产出

原型新增 `etl/export_bundle.py`：

```bash
uv run python etl/export_bundle.py --out dist/bundle-2026.11.23.1
```

规则：

1. **先校验再打包**：检查 `ancient_index.json` 的版本戳与当前 knowledge/corpus 哈希一致，
   不一致就报错并提示先重跑 `build_ancient_index.py`，不导出“半新半旧”的包
2. 原子写入：先写临时目录，`manifest.json` 最后写，成功后 rename
3. 输出摘要：文件数、总大小、各 count、bundle_version
4. 不含时间戳以外的随机内容，同样的输入产出同样的哈希（`created_at` 除外）

打包耗时目标 <30 秒（只是拷贝 + 哈希，不重算）。

### 4.4 新项目侧：三步构建

```bash
export TCM_BUNDLE_DIR=/srv/bundles/2026.11.23.1
uv run python -m tcm_inference.cli bootstrap
# 等价于
uv run python -m etl.import_graph      # 包 → Neo4j（校验 manifest、写 bundle_version）
uv run python -m etl.build_vectors     # 语料 → ONNX 向量 + vectors/manifest.json
uv run python -m etl.verify            # 计数/哈希/样例查询
```

`bootstrap` 幂等：图中 `bundle_version` 与包一致则跳过导图；向量 manifest 已存在且语料哈希一致
则跳过编码。包缺失或校验失败时，报错信息直接给出原型侧的导出命令，不进入半初始化状态。

## 5. 图谱：让“只读图谱”成立

### 5.1 现有缺口

原型的 `GraphKnowledge` 虽连 Neo4j，但 `term_index` / `pattern_index` 仍调用 `store.expansions()`、`extra_patterns()` 读两个 JSON。只切 backend 并不能满足要求。

### 5.2 设计

- 结构关系沿用现有 label/关系：证型、判据、方、药、别名、来源、映射、候选池
- `TCM_Meta` 扩到 6 个 key：`l1`、`syndromes`、`safety`、`herbs`、`expansions`、`patterns`
- 在线启动一次拉回 6 份 payload，在内存构建词表索引与判据表；运行期不再触碰任何知识文件

**不做**：把 808 个词条拆成 `(:Term)` 节点。拆开更“图”，但启动要多几千次跳转，2C2G 上不划算；Meta blob 一次读取、解析 <0.1s。结构关系仍是真正的图，词表只是运行期索引。

## 6. 在线：状态机与步骤

### 6.1 状态

```python
class Evidence(BaseModel):
    atom_id: str
    source: Literal["text", "click", "tongue_model", "pulse_device", "doctor"]
    confidence: float
    raw: str | None = None
    model_version: str | None = None
    corrected_from: str | None = None

class InferenceState(BaseModel):
    session_id: str
    case_id: str | None            # 上层病历模块使用，推理不解释
    schema_version: str
    knowledge_version: str         # 来自 bundle manifest
    stage: Stage                   # created/normalized/diagnosed/awaiting_followup/
                                   # formulated/completed/halted
    input: PatientInput            # text / clicked / profile
    evidence: dict[str, Evidence]
    diagnosis: DiagnosisSnapshot | None
    followup: FollowupRequest | None
    formulas: FormulaSnapshot | None
    ancient: AncientEvidence | None
    audit: list[AuditEvent]
```

### 6.2 步骤契约

```python
class Step(Protocol):
    name: str
    def precheck(self, state) -> None          # 不满足抛 StepNotReady
    def apply(self, state, deps) -> InferenceState
```

| 步骤 | 前提 | 产出 |
|---|---|---|
| ingest | 任意 | 合并文本/点选/舌脉/医生修正 |
| normalize | 有 text | 原子（规则；可选 LLM 精排） |
| diagnose | 有 evidence | 候选、档位、分数、缺失项 |
| followup | diagnosed | 按信息增益排序的问题 |
| formulas | 有可用 top | 首选/备选 + 安全原因 |
| ancient | 有 top | 映射方 + 语义方 + verdict |
| finalize | formulas 完成 | 组装不可变 Result 快照（无 LLM） |

### 6.3 失效规则（关键）

证据变化后（新增症状、医生改舌象、追问回答），**清空 `diagnosis/followup/formulas/ancient`，`stage` 回退到 `normalized`**，并记 `audit.invalidated_by=evidence_change`。每一步都从状态重算，保证不会用陈旧结论出方。

### 6.4 与 Agent tools 的映射

`extract_symptoms` → ingest+normalize；`select_symptoms`/`submit_tongue`/`submit_pulse` → ingest；`diagnose` → diagnose；`ask_followup` → followup；`recommend_formulas` → formulas+ancient。工具间不互相调用，只读写同一份状态。

## 7. LangChain 边界

| 用 | 用途 |
|---|---|
| `ChatOpenAI` | 指向 DashScope 兼容端点，换厂商只改配置 |
| `with_structured_output` | 原子选择、fusion verdict 的结构化输出 |
| `Embeddings` 自定义类 | ONNX bge 后端，可切云端 |
| `InMemoryVectorStore` | 古籍检索，后续可换 FAISS/云向量库 |
| `ChatPromptTemplate` | prompt 与代码分离 |

**不用**：`GraphCypherQAChain`（LLM 生成 Cypher 不可控）、LCEL 编排确定性步骤、通用 retriever（短清单是字符 2-gram + BM25 定制）。

结构化输出先过名称白名单：未知原子丢弃并记 audit；未知比例 >30% 整次作废、回退词法。解析失败重试 1 次。

## 8. 配置、错误与可观测

配置全部走环境变量（pydantic-settings）：`TCM_NEO4J_*`、`TCM_EMBED_*`、`TCM_LLM_*`、`TCM_ARTIFACT_DIR`。凭据不落文件。

启动三项检查：Neo4j 可连、Meta 六键齐、向量 manifest 与 embedding 配置一致；任一失败直接退出。

```
TcmError
├── ConfigError
├── GraphUnavailable       启动期致命；请求期（将来）503
├── ArtifactMismatch
├── StepNotReady
└── LLMUnavailable
```

只有 LLM 能力允许降级（原子退词法、fusion 退纯映射）；图与向量不降级，取消原型 `backend=json` 的静默回退。

audit 事件记录 step、耗时、LLM token、失效原因；结果快照带 `knowledge_version` 与 `model_versions`，供疗效回溯模块按版本分析。

## 9. 舌象项目与契约

### 9.1 结构

`model.py`（双 ResNet50：v17 四轴 + v24 舌形）、`predictor.py`（前向、阈值、三态）、`quality.py`（质量门控）、`thresholds.py`、`cli.py`。

权重不进 git：从原型 `out/v17_tdx/model.pt`、`out/v24_shape_only/model.pt` 拷贝到 `models/`，
`models/README.md` 记录来源、sha256 与阈值文件版本；`predictor` 启动时校验 sha256。

### 9.2 依赖（不重装 torch）

```bash
uv pip install --python D:/workspace/env/miniconda3/envs/py310/python.exe -r requirements.lock
```

已满足的包跳过；换机器用同一 lock 复原。训练、数据加载、评测全部留在原型。

### 9.3 契约

```json
{
  "schema_version": "tongue_atoms.v1",
  "atoms": [{"atom_id": "L1-T002", "name": "舌淡", "confidence": 0.81}],
  "status": {"L1-T002": "present", "L1-T012": "absent", "L1-T004": "not_assessed"},
  "quality": {"level": "warn", "issues": []},
  "model_versions": {"axes": "v17_tdx", "shape": "v24_shape_only"},
  "elapsed_ms": 214
}
```

payload 不含 `source`：证据来源（模型/仪器/医生）由调用方传入 inference。`absent` 与 `not_assessed` 必须分开。

**契约所有权**：schema 由 inference 维护（`contracts/tongue_atoms.v1.json`），tongue 存一份副本；
两边各有一个测试校验自身实现与该 schema 一致，`schema_version` 不匹配时拒绝解析。

## 10. 资源预算与部署（2C2G）

| 组件 | 常驻内存（估） | 说明 |
|---|---|---|
| Python + 依赖 | ~250MB | onnxruntime/langchain/neo4j-driver |
| ONNX bge-small | ~150MB | 权重 + 运行时 |
| 向量矩阵 | ~45MB | 21k × 512 float32 |
| Neo4j | ~1.0GB | heap 512m + pagecache 256m + 开销 |
| 系统与其他 | ~300MB | |
| **合计** | **~1.75GB** | 余量小，需压测 |

调优顺序：Neo4j `heap=512m/pagecache=256m` → 若 OOM 降到 `384m/128m` → 仍不足则把向量矩阵换 float16（减半）。不引入 Redis/消息队列，保持单进程。

## 11. 扩展点（用户/病历/疗效）

- 推理不存用户：`PatientInput` 只带 age/pregnancy/lactation/conditions
- `case_id` 透传不解释；结果快照不可变，由上层持久化
- 结果含 `knowledge_version`、`model_versions`、逐条判据命中 → 疗效回溯可按版本分组
- 唯一入口 `service.py`，依赖注入（repository/llm/embedder/clock），测试可替换
- 未来 API 层负责鉴权与病历拼接，不进入 `steps/`

## 12. 迁移与删除清单

| 迁入 inference | 删除（留在原型） |
|---|---|
| 四层文本匹配 + 否定 | `backend="json"` 及运行期知识文件读取 |
| 短清单（BM25 + 两路语义） | ablation、`--fusion` 开关（fusion 常开） |
| 档位/加权/复合证 | LLM 患者端改写（rewrite/compose 文案） |
| 安全校验 | 224 模型路径与双分辨率回退 |
| 指南方映射 + 古籍语义 + fusion | `eval/` 实验脚本（55 例转 fixture） |
| 脉象报告映射 | `merge_*` 一次性 ETL、probe、stress |
| 医生舌象修正（证据层） | `--trace/--verbose` 等调试分支 |

原型侧唯一改动：新增 `etl/export_bundle.py`。

## 13. 测试与验收

- 单元：匹配、短清单、档位、安全、状态失效
- 集成：FakeRepository + Stub LLM 回放 55 例
- 契约：舌象 payload schema 双向校验
- 离线：导图后计数/哈希/样例查询

**验收线**

1. 55 例 gold：Top-1 51/51、档位 51/52、配对 2/2
2. `grep -r "knowledge/" src/` 无知识文件读取
3. Neo4j 不可达时启动即失败
4. 空环境 `bootstrap` ≤10 分钟（不含 Neo4j 安装）
5. 舌象 CLI 输出通过契约校验

## 14. 里程碑

1. 骨架：config/domain/repository 协议 + Fake
2. 离线：export_bundle（原型）+ import_graph/verify
3. 核心推理：归一/辨证/安全 + 单测
4. 检索与 LLM：向量/古籍/fusion/结构化输出
5. 状态机 service + 55 例回放
6. tongue 抽取 + 契约 + 自检
7. 文档与部署说明

## 15. 风险

| 风险 | 应对 |
|---|---|
| Neo4j 在 2G 上 OOM | 按第 10 节逐级降 heap；必要时向量 float16 |
| ONNX 与 torch 向量有偏差 | ONNX 在原型/tongue 环境导出（那里有 torch），inference 只加载；抽样比对余弦 ≥0.999，否则改用云端 embedding |
| DashScope 工具调用不支持结构化输出 | 退回 JSON mode + 白名单校验（已设计） |
| 发布包与图版本漂移 | manifest 全文件 sha256 + 图中 bundle_version + bootstrap 幂等检查 |
| 短清单语义路在 CPU 上延迟 | 实测 bge-small 单句几十毫秒；超阈值则合并分句编码 |
