# 知识图谱后端（原型验证阶段）

本目录承载"JSON 数据完整镜像进 Neo4j + 等价推理路线"的原型验证产物。
设计见 `docs/archive/specs/2026-11-14-neo4j-migration-design.md`，
实施步骤见 `docs/archive/plans/2026-11-14-neo4j-migration.md`。

**默认后端仍是 `json`**，图谱路线需显式启用；本目录的脚本不会改变默认行为。

## 凭据

连接凭据只从环境变量读取，**不写入任何文件、日志或报告**：

```bash
export NEO4J_PASSWORD='<你的密码>'        # 必需，缺失即报错
export NEO4J_URI='bolt://localhost:7687'  # 可选，默认值即此
```

本机实测环境：Neo4j 4.2.1，用户 `neo4j`。

## 三步重放

`snapshot/` 已随仓库提交，**重放导入不需要源数据、不需要 GPU、不需要模型缓存**。

```bash
# 1. （仅当源 JSON 变更后才需要）重新导出确定性快照
uv run python -c "from graph.export_snapshot import export; export('graph/snapshot')"

# 2. 导入本机图库（幂等，只清 TCM_ 前缀标签）
uv run python -c "from graph.import_to_neo4j import import_all; from pathlib import Path; import_all(Path('graph/snapshot'))"

# 3. 双后端逐字段等价校验 + 内存/延迟报告
uv run python graph/verify_equivalence.py
```

只做验证、不重跑导出时，直接从第 2 步开始即可。

## 在线使用

```bash
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --backend graph --trace
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀"               # 默认 json
```

图未启动、认证失败或驱动缺失时，`--backend graph` 会**明确报错**，
不会静默退回 JSON 后端。BM25 回退路径仅在 JSON 后端支持。

## 边界声明

本目录的全部取值（`TOP_N=100`、三路权重、快照体积、Neo4j 版本、零依赖约束等）
都是**原型为验证可行性所选**，不代表实际作品的参数。
