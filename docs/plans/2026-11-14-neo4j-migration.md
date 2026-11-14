# 知识图谱迁移 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 把现有 JSON 知识数据完整镜像进本地 Neo4j，并新增一条与默认 JSON 路线逐字段等价的图谱推理路线，产出可离线重放的快照、脚本与对比报告。

**Architecture:** 离线侧 `export_snapshot.py`（纯标准库，无需 GPU）把六个知识 JSON + `corpus.jsonl` + `ancient_index.json` 反规范化成入库的确定性快照，`import_to_neo4j.py` 幂等导入；在线侧 `run(backend=...)` 在同一进程里切换 `Knowledge`/`Corpus` 与 `GraphKnowledge`/`GraphCorpus`，算法主体复用，仅把药材归一、安全规则与古籍佐证检索下推到 Cypher。默认 `json`，图谱路线显式启用。

**Tech Stack:** Python 3.13 + `uv`、`neo4j` 官方 driver、Neo4j 4.2.1（bolt://localhost:7687）、`unittest`、标准库 `hashlib`/`json`。凭据来自 `NEO4J_PASSWORD`。

依据：`docs/superpowers/specs/2026-11-14-neo4j-migration-design.md`。项目根 `D:/workspace/src/tcm`，以下命令均在此目录执行。

---

## 前置事实（实施前必读）

| 事实 | 值 |
|---|---|
| `Knowledge` | `agent/store.py:23` 的 dataclass，字段 `l1/syndromes/herbs/safety`；方法 `symptoms/groups/atom/recognition_cap/herb_index/name_resolution/resolve_herb/canonical_herb/term_index/pattern_index` |
| `Corpus` | `agent/retrieve.py:21`；`available/docs/doc_texts/avg_len/_postings_for/idf/search/doc` |
| `rank_ancient` | `agent/rerank.py:210`，签名 `(query_terms, syndrome, kb, corpus, exclude, top_k=2, pool=60, trace=None)` |
| `run` | `agent/pipeline.py:81`，已有 `top_k_ancient`、`kb`、`corpus`、`ablation`、`use_llm` 等参数 |
| **normalize 的硬约束** | `agent/normalize.py:40` 直接 `index = kb.term_index` 并 `sorted(index, key=len)` 做全量最长匹配。故 `term_index`/`pattern_index` **必须仍是完整 dict**，不能改成逐词 Cypher。且 `term_index` 读的是 `l1["symptoms"][].l2_matches`（**不是** `l2_expansions`），`groups` 读 `syndromes["groups"]`，所以 `Meta` 必须保存**完整的原始 JSON dict**，不能用节点字段拼装 |
| **rewrite 的硬约束** | `agent/rewrite.py:48` 遍历 `kb.herb_index` 的键做文本匹配；`herb_index` 由 `herbs["herbs"]` 的 707 味及其自带 `aliases` 构造。若把 13,516 条别名合并进 `herbs` Meta，会改变医生端改写结果、破坏等价。故 **`Meta.herbs` 保留原始 707 味数组**，13,516 条别名只合并进 `Herb` 节点的 `aliases` 属性供 Cypher 查询 |
| 规模 | 20,989 `Formula`、6,089 `Source`、707 `Herb`、95 `Atom`、23 `Syndrome`、31 `GuideFormula`；`CONTAINS` 145,013、`SOURCED_FROM` 20,989、`MATCHES` 2,300 |
| 现有回归基线 | 83 项测试 OK、评测 Top-1 51/51、裕度 0.207、冒烟 PASS、`ERR 0` |
| 忽略规则 | `.cache/`、`data/`、`.tmp/` 被忽略；`graph/` 与 `knowledge/` 入库 |

**标签统一 `TCM_` 前缀**（如 `:TCM_Formula`），导入清空时只删自己的标签，不动本机图库其他数据。

---

## 任务总览

| # | 任务 | 主要产物 |
|---|---|---|
| 1 | 依赖、图 schema 与连接契约 | `pyproject.toml`、`graph/schema.cypher`、`tests/test_graph_backend.py` |
| 2 | 确定性快照导出（L1） | `graph/export_snapshot.py`、`graph/snapshot/*`、`tests/test_graph_snapshot.py` |
| 3 | 幂等导入（L2） | `graph/import_to_neo4j.py`、`tests/test_graph_import.py` |
| 4 | `GraphKnowledge` 适配器 | `agent/graph_kb.py`、`tests/test_graph_kb.py` |
| 5 | `GraphCorpus` 与佐证检索分支 | `agent/graph_kb.py`、`agent/rerank.py`、`tests/test_graph_retrieve.py` |
| 6 | `backend` 开关接入 | `agent/pipeline.py`、`main.py`、`tests/test_graph_pipeline.py` |
| 7 | 等价校验与报告（L3） | `graph/verify_equivalence.py`、`graph/EQUIVALENCE_REPORT.md`、`graph/query_examples.cypher` |
| 8 | 全量回归与文档收尾 | `README.md`、工作日志、最终提交 |

每个任务都遵循：写失败测试 → 跑出失败 → 最小实现 → 跑通 → 提交。

---

### Task 1: 依赖、图 schema 与连接契约

**Files:**
- Modify: `pyproject.toml`（经 `uv add`）
- Create: `graph/schema.cypher`、`graph/README.md`、`tests/test_graph_backend.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_backend.py
import os
import unittest
from unittest.mock import patch


class TestGraphDriver(unittest.TestCase):
    def test_driver_importable(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec("neo4j"))

    def test_password_never_in_source(self):
        pwd = os.environ.get("NEO4J_PASSWORD")
        if not pwd:
            self.skipTest("未设置 NEO4J_PASSWORD")
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        for p in list((root / "graph").rglob("*.py")) + list((root / "agent").glob("*.py")):
            self.assertNotIn(pwd, p.read_text(encoding="utf-8"), str(p))

    def test_uri_default(self):
        from agent.graph_kb import DEFAULT_URI
        self.assertEqual(DEFAULT_URI, "bolt://localhost:7687")
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_backend -v
```
Expected: `FAIL` — `ModuleNotFoundError: No module named 'neo4j'`，且 `agent.graph_kb` 不存在。

**Step 3: 最小实现**

```bash
uv add neo4j
```

`graph/schema.cypher`（Neo4j 4.2 语法）：

```cypher
CREATE CONSTRAINT tcm_formula_id IF NOT EXISTS ON (f:TCM_Formula) ASSERT f.formula_id IS UNIQUE;
CREATE CONSTRAINT tcm_herb_name IF NOT EXISTS ON (h:TCM_Herb) ASSERT h.name IS UNIQUE;
CREATE CONSTRAINT tcm_atom_id IF NOT EXISTS ON (a:TCM_Atom) ASSERT a.atom_id IS UNIQUE;
CREATE CONSTRAINT tcm_syndrome_id IF NOT EXISTS ON (s:TCM_Syndrome) ASSERT s.syndrome_id IS UNIQUE;
CREATE CONSTRAINT tcm_source_id IF NOT EXISTS ON (s:TCM_Source) ASSERT s.source_id IS UNIQUE;
CREATE INDEX tcm_herb_aliases IF NOT EXISTS FOR (h:TCM_Herb) ON (h.aliases);
CREATE INDEX tcm_match_rank IF NOT EXISTS FOR ()-[m:TCM_MATCHES]-() ON (m.rank);
```

`agent/graph_kb.py` 先只放常量与连接工厂：

```python
"""图谱后端适配器。driver 延迟导入，backend=json 时完全不加载。"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URI = "bolt://localhost:7687"


def _driver():
    from neo4j import GraphDatabase
    pwd = os.environ.get("NEO4J_PASSWORD")
    if not pwd:
        raise RuntimeError("未设置 NEO4J_PASSWORD：图谱后端需要凭据，且凭据不得写入文件")
    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    return GraphDatabase.driver(uri, auth=("neo4j", pwd))


def cypher(query: str, **params) -> list[dict]:
    """同步只读/写入查询；调用方负责显式事务边界。"""
    d = _driver()
    try:
        with d.session() as s:
            return [r.data() for r in s.run(query, **params)]
    finally:
        d.close()
```

`graph/README.md` 写清三步重放命令与 `NEO4J_PASSWORD` / `NEO4J_URI` 说明，明确"密码不入库"。

**Step 4: 跑通**

```bash
uv run python -m unittest tests.test_graph_backend -v
```
Expected: `OK (3 tests)`（凭据相关用例在无环境变量时 skip）。

**Step 5: 提交**

```bash
git add pyproject.toml uv.lock graph/schema.cypher graph/README.md agent/graph_kb.py tests/test_graph_backend.py
git commit -m "feat(graph): 接入 neo4j driver 与 TCM_ 标签 schema"
```

---

### Task 2: 确定性快照导出（L1）

**Files:**
- Create: `graph/export_snapshot.py`、`tests/test_graph_snapshot.py`
- Create: `graph/snapshot/*.jsonl` + `manifest.json`（脚本产物，入库）

**Step 1: 写失败测试**

```python
# tests/test_graph_snapshot.py
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestSnapshot(unittest.TestCase):
    def test_manifest_and_counts(self):
        m = json.loads((ROOT / "graph/snapshot/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["counts"]["formula"], 20989)
        self.assertEqual(m["counts"]["source"], 6089)
        self.assertEqual(m["counts"]["herb"], 707)
        self.assertEqual(m["counts"]["matches"], 2300)
        for name, digest in m["source_hashes"].items():
            p = ROOT / name
            self.assertEqual(
                hashlib.sha256(p.read_bytes()).hexdigest()[:16], digest, name
            )

    def test_deterministic_across_hash_seed(self):
        code = (
            "import sys; sys.path.insert(0, r'%s'); "
            "from graph.export_snapshot import export; "
            "export(r'%s')" % (str(ROOT), "%s")
        )
        outs = []
        for seed in ("0", "7"):
            with tempfile.TemporaryDirectory() as d:
                env = dict(__import__("os").environ, PYTHONHASHSEED=seed)
                subprocess.run([sys.executable, "-c", code % d], cwd=str(ROOT),
                               env=env, check=True, capture_output=True)
                files = sorted(Path(d).rglob("*.jsonl"))
                outs.append(hashlib.sha256(
                    b"".join(f.read_bytes() for f in files)).hexdigest())
        self.assertEqual(outs[0], outs[1])

    def test_every_formula_id_stable(self):
        lines = (ROOT / "graph/snapshot/nodes_formula.jsonl").read_text(
            encoding="utf-8").splitlines()
        ids = [json.loads(l)["formula_id"] for l in lines if l.strip()]
        self.assertEqual(len(ids), 20989)
        self.assertEqual(len(set(ids)), 20989)
        self.assertEqual(ids, sorted(ids))
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_snapshot -v
```
Expected: `FAIL` — `graph/snapshot/manifest.json` 不存在。

**Step 3: 最小实现**

`graph/export_snapshot.py` 契约（纯标准库，不依赖 GPU / 模型 / driver）：

```python
SOURCES = {
    "knowledge/syndromes.json": None,
    "knowledge/l1_symptoms.json": None,
    "knowledge/herb_properties.json": None,
    "knowledge/safety_rules.json": None,
    "knowledge/syndrome_function_map.json": None,
    ".cache/corpus.jsonl": None,
    ".cache/ancient_index.json": None,
}


def formula_id(name: str, source: str, composition: str) -> str:
    return hashlib.sha256(f"{name}|{source}|{composition}".encode()).hexdigest()[:16]


def _write(path, rows):
    """按主键排序后逐行写 JSON，保证字节确定。"""
    rows = sorted(rows, key=lambda r: json.dumps(r, ensure_ascii=False, sort_keys=True))
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def export(out_dir) -> dict:
    """L0 -> L1。返回 manifest dict。所有 dict/set 先排序，浮点原样搬运不重算。"""
```

要产出的文件与每行字段：

| 文件 | 每行字段 |
|---|---|
| `nodes_syndrome.jsonl` | `syndrome_id,name,treatment_principle,primary,secondary,tongue,pulse,treatment,manifestations,anchors,exclude` |
| `nodes_atom.jsonl` | `atom_id,name,axis,category,colloquial,l2_expansions,recognition_cap` |
| `nodes_herb.jsonl` | `name,pinyin,latin,aliases,flavors,nature,meridians,toxicity_level`；`aliases` = 该味药材自带别名 **∪** `name_resolution` 中映射到它的全部写法，去重排序（约 13,516 条汇总） |
| `nodes_formula.jsonl` | `formula_id,name,function,composition_raw,composition,usage,authority,source` |
| `nodes_source.jsonl` | `source_id,name,kind` |
| `nodes_guide_formula.jsonl` | `gf_id,syndrome_id,name,evidence,strength,enabled,composition,dosage,course` |
| `nodes_meta.jsonl` | `key,payload`（原样完整 JSON 文本）。固定 5 个 key：`l1`=完整 `l1_symptoms.json`、`syndromes`=完整 `syndromes.json`、`safety`=完整 `safety_rules.json`、`herbs`=`herb_properties.json` **去掉 `name_resolution`** 后的完整 dict、`function_map`=完整 `syndrome_function_map.json` |
| `edges_contains.jsonl` | `formula_id,herb_name,raw_name` |
| `edges_sourced_from.jsonl` | `formula_id,source_id` |
| `edges_matches.jsonl` | `syndrome_id,formula_id,rank,sem,lex,comp,auth,total,reasons,function,composition,source,usage,authority` |
| `edges_criterion.jsonl` | `syndrome_id,atom_id,no,tier,alternatives,modifiers,src` |
| `edges_recommends.jsonl` | `syndrome_id,gf_id` |
| `edges_incompatible.jsonl` / `edges_antagonizes.jsonl` | `herb_a,herb_b` |
| `manifest.json` | `schema_version:1`、`source_hashes`（每个源文件 sha256 前 16 位）、`counts`（各节点/边数，含 `alias_count:13516`）、`generator` |

13,516 条 `name_resolution` 映射**不单独建边表**，汇总进 `nodes_herb.jsonl` 的 `aliases` 数组，
对应规格 §6.3 的"`Herb.aliases[]` + 精确索引"。

实现要点：
- `composition` 用与 `etl/build_ancient_index.py::parse_composition` 相同的切分规则（直接复制该纯函数逻辑，避免跨环境 import）
- `syndromes.json` 的 `formulas[].composition` 是**字符串形式的 Python list**，用 `ast.literal_eval` 解析
- `MATCHES` 边直接用 `ancient_index.json` 每证型 100 候选的全部字段，不重算分数
- `Meta.payload` 用 `json.dumps(..., ensure_ascii=False, sort_keys=True)` 保证确定
- 浮点（如 `total`、`authority`）原样搬运，不做 round / 运算

**Step 4: 跑通**

```bash
uv run python -c "from graph.export_snapshot import export; export('graph/snapshot')"
uv run python -m unittest tests.test_graph_snapshot -v
```
Expected: `OK (3 tests)`；`graph/snapshot/` 约 15–20 MB。

**Step 5: 提交**

```bash
git add graph/export_snapshot.py graph/snapshot/ tests/test_graph_snapshot.py
git commit -m "feat(graph): 确定性快照导出（L1），含源哈希与 manifest"
```

---

### Task 3: 幂等导入（L2）

**Files:**
- Create: `graph/import_to_neo4j.py`、`tests/test_graph_import.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_import.py
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


class TestImport(unittest.TestCase):
    def setUp(self):
        if not os.environ.get("NEO4J_PASSWORD"):
            self.skipTest("未设置 NEO4J_PASSWORD")
        try:
            from agent.graph_kb import cypher
            cypher("RETURN 1 AS ok")
        except Exception as e:
            self.skipTest(f"Neo4j 不可达: {type(e).__name__}")

    def test_manifest_mismatch_rejected(self):
        from graph.import_to_neo4j import import_all
        with patch("graph.import_to_neo4j._check_manifest", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                import_all(ROOT / "graph/snapshot")

    def test_import_idempotent(self):
        from graph.import_to_neo4j import import_all
        from agent.graph_kb import cypher
        import_all(ROOT / "graph/snapshot")
        a = cypher("MATCH (f:TCM_Formula) RETURN count(f) AS c")[0]["c"]
        import_all(ROOT / "graph/snapshot")
        b = cypher("MATCH (f:TCM_Formula) RETURN count(f) AS c")[0]["c"]
        self.assertEqual(a, b)
        self.assertEqual(a, 20989)
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_import -v
```
Expected: `FAIL` — `graph.import_to_neo4j` 不存在（若图不可达则 skip，此时改用 `NEO4J_PASSWORD` 已设置的环境跑）。

**Step 3: 最小实现**

`graph/import_to_neo4j.py`：

```python
BATCH = 5000


def _check_manifest(snap: Path) -> bool:
    m = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    for rel, digest in m["source_hashes"].items():
        p = ROOT / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()[:16] != digest:
            return False
    return m.get("schema_version") == 1


def _batched(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
            if len(rows) >= BATCH:
                yield rows
                rows = []
    if rows:
        yield rows


def import_all(snap: Path) -> None:
    if not _check_manifest(snap):
        raise RuntimeError("manifest 源哈希或 schema 版本不符，请重跑 export_snapshot.py")
    from agent.graph_kb import cypher
    cypher("MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'TCM_') "
           "DETACH DELETE n")           # 只清自己的标签，不动库里其他数据
    for name, query in NODE_QUERIES.items():
        for rows in _batched(snap / f"nodes_{name}.jsonl"):
            cypher(query, rows=rows)
    for name, query in EDGE_QUERIES.items():
        for rows in _batched(snap / f"edges_{name}.jsonl"):
            cypher(query, rows=rows)
```

每个 `NODE_QUERIES` / `EDGE_QUERIES` 用 `UNWIND $rows AS row MERGE ... SET ...`，例如：

```cypher
UNWIND $rows AS row
MERGE (f:TCM_Formula {formula_id: row.formula_id})
SET f.name=row.name, f.function=row.function, f.composition=row.composition,
    f.usage=row.usage, f.authority=row.authority, f.source=row.source
```

```cypher
UNWIND $rows AS row
MATCH (f:TCM_Formula {formula_id: row.formula_id}), (h:TCM_Herb {name: row.herb_name})
MERGE (f)-[c:TCM_CONTAINS]->(h) SET c.raw_name=row.raw_name
```

`MATCHES` 边同理，`SET m.rank=..., m.sem=..., ...`，供 §7 的 `ORDER BY m.rank` 使用。
先执行 `graph/schema.cypher` 建约束（用 `cypher()` 逐条执行，忽略 `IF NOT EXISTS` 已存在的结果）。

**Step 4: 跑通**

```bash
NEO4J_PASSWORD=... uv run python -c "from graph.import_to_neo4j import import_all; from pathlib import Path; import_all(Path('graph/snapshot'))"
uv run python -m unittest tests.test_graph_import -v
```
Expected: `OK (2 tests)`；`MATCH (f:TCM_Formula) RETURN count(f)` = 20989。

**Step 5: 提交**

```bash
git add graph/import_to_neo4j.py tests/test_graph_import.py
git commit -m "feat(graph): 幂等导入 L2，TCM_ 标签隔离与 manifest 校验"
```

---

### Task 4: `GraphKnowledge` 适配器

**Files:**
- Modify: `agent/graph_kb.py`
- Create: `tests/test_graph_kb.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_kb.py
import os
import unittest
from agent.store import load_knowledge


class TestGraphKnowledge(unittest.TestCase):
    def setUp(self):
        if not os.environ.get("NEO4J_PASSWORD"):
            self.skipTest("未设置 NEO4J_PASSWORD")
        try:
            from agent.graph_kb import GraphKnowledge
            self.g = GraphKnowledge()
        except Exception as e:
            self.skipTest(f"图不可达: {type(e).__name__}")
        self.j = load_knowledge()

    def test_resolve_herb_equivalent(self):
        for name in ("半夏", "炙甘草", "党参", "茯苓", "不存在的药"):
            self.assertEqual(self.g.resolve_herb(name), self.j.resolve_herb(name), name)

    def test_canonical_herb_equivalent(self):
        for name in ("半夏", "制附子", "姜半夏"):
            self.assertEqual(self.g.canonical_herb(name), self.j.canonical_herb(name), name)

    def test_term_index_equivalent(self):
        self.assertEqual(self.g.term_index, self.j.term_index)

    def test_atom_and_symptoms_equivalent(self):
        self.assertEqual(self.g.atom("L1-S003"), self.j.atom("L1-S003"))
        self.assertEqual(self.g.symptoms, self.j.symptoms)
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_kb -v
```
Expected: `FAIL` — `cannot import name 'GraphKnowledge'`。

**Step 3: 最小实现**

关键决策（写进实现注释）：**继承 `Knowledge`，只覆盖 `resolve_herb` / `canonical_herb`**。
四个原始 dict 从 `TCM_Meta` 节点一次性取回后交给父类，保证
`normalize` / `diagnose` / `safety` / `rewrite` 的算法逐字复用；
13,516 条别名不进 `Meta.herbs`，故不常驻、也不改变 `herb_index` 的键集合。

```python
import json
from agent.store import Knowledge


class GraphKnowledge(Knowledge):
    def __init__(self):
        meta = {r["key"]: json.loads(r["payload"])
                for r in cypher("MATCH (m:TCM_Meta) RETURN m.key AS key, "
                                "m.payload AS payload")}
        super().__init__(
            l1=meta["l1"],
            syndromes=meta["syndromes"],
            herbs=meta["herbs"],          # 原始 707 味，不含 name_resolution
            safety=meta["safety"],
        )
        self._cypher = cypher
        self._graph_backend = True

    def resolve_herb(self, name: str):
        hit = self.herb_index.get(name)   # 与 JSON 路线同顺序、同结果
        if hit:
            return hit
        rows = self._cypher(
            "MATCH (h:TCM_Herb) WHERE $name = h.name OR $name IN h.aliases "
            "RETURN h.name AS name, h.toxicity_level AS toxicity_level, "
            "h.nature AS nature, h.flavors AS flavors, h.meridians AS meridians "
            "LIMIT 1", name=name)
        return dict(rows[0]) if rows else None

    def canonical_herb(self, name: str):
        rec = self.resolve_herb(name)
        return rec["name"] if rec else None
```

`term_index` / `pattern_index` / `herb_index` / `groups` 全部由父类基于
`Meta` 里的**原始完整 JSON** 构造，因此与 JSON 路线完全一致，
`normalize` 与 `rewrite` 一行都不用改。这满足规格 §7"取数走 Cypher"，
同时把"减轻大 JSON 占用"落在真正的大头（`name_resolution` 875K 与
`corpus.jsonl` 8.9M）上，而不是靠改写算法换取。

`resolve_herb` 经 Cypher 返回记录时，字段只取 `safety.py` 实际读到的
`name` / `toxicity_level` / `nature` / `flavors` / `meridians`；
若 `tests/test_graph_kb.py` 的逐字段等价测试暴露另有字段被读取，
按测试补齐，不得猜测。

**Step 4: 跑通**

```bash
uv run python -m unittest tests.test_graph_kb -v
```
Expected: `OK (4 tests)`。

**Step 5: 提交**

```bash
git add agent/graph_kb.py tests/test_graph_kb.py
git commit -m "feat(graph): GraphKnowledge 适配器，继承复用算法、覆盖大表查询"
```

---

### Task 5: `GraphCorpus` 与佐证检索分支

**Files:**
- Modify: `agent/graph_kb.py`、`agent/rerank.py:210-240`
- Create: `tests/test_graph_retrieve.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_retrieve.py
import os
import unittest
from agent.ancient_index import load_index
from agent.graph_kb import graph_ancient_candidates


class TestGraphRetrieve(unittest.TestCase):
    def setUp(self):
        if not os.environ.get("NEO4J_PASSWORD"):
            self.skipTest("未设置 NEO4J_PASSWORD")
        self.idx, st = load_index()
        if self.idx is None:
            self.skipTest("静态索引未构建")

    def test_matches_topn_equivalent(self):
        for sid in ("S-01", "S-05", "S-14", "S-21", "S-22"):
            a = [c["name"] for c in self.idx["syndromes"][sid]["candidates"][:2]]
            b = [c["name"] for c in graph_ancient_candidates(sid, 2)]
            self.assertEqual(a, b, sid)

    def test_search_not_supported(self):
        from agent.graph_kb import GraphCorpus
        with self.assertRaises(NotImplementedError):
            GraphCorpus().search(["胃脘"], top_k=5)
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_retrieve -v
```
Expected: `FAIL` — `graph_ancient_candidates` 不存在。

**Step 3: 最小实现**

`agent/graph_kb.py` 增加：

```python
class GraphCorpus:
    """与 Corpus 同名接口；图谱后端不走 BM25，故 search 明确抛错。"""
    def __init__(self):
        self.available = True

    @property
    def docs(self):
        raise RuntimeError("图谱后端不提供全量 docs，请用 doc()/佐证检索")

    doc_texts = docs
    avg_len = docs

    def search(self, terms, top_k=20):
        raise NotImplementedError(
            "BM25 回退仅在 JSON 后端支持（Neo4j 4.2 无内置 BM25）；"
            "图谱后端请走 MATCHES 关系")

    def idf(self, term):
        raise NotImplementedError("BM25 仅在 JSON 后端支持")


def graph_ancient_candidates(syndrome_id: str, top_k: int) -> list[dict]:
    return cypher(
        "MATCH (s:TCM_Syndrome {syndrome_id:$sid})-[m:TCM_MATCHES]->(f:TCM_Formula) "
        "RETURN f.name AS name, f.composition AS composition, f.source AS source, "
        "f.usage AS usage, f.authority AS authority, f.function AS function, "
        "m.total AS total, m.reasons AS reasons "
        "ORDER BY m.rank ASC LIMIT $k", sid=syndrome_id, k=top_k)
```

`agent/rerank.py::rank_ancient` 开头加分支（**在 `load_index()` 之前**）：

```python
if getattr(kb, "_graph_backend", False):
    from .graph_kb import graph_ancient_candidates
    rows = graph_ancient_candidates(syndrome.syndrome_id, top_k)
    if trace is not None:
        trace.append("古籍方：使用图谱后端（MATCHES 关系 Cypher 检索）")
    out = []
    for r in rows:
        name = r["name"]
        if name in exclude:
            continue
        comp = list(r["composition"] or [])
        if len(comp) < MIN_HERBS:
            continue
        if any((rec := kb.resolve_herb(h)) and int(rec.get("toxicity_level", 0)) >= 3
               for h in comp):
            continue
        out.append(FormulaCandidate(
            name=name, source_kind="ancient", composition=comp,
            local_source=r["source"], local_usage=r["usage"], dosage=r["usage"],
            score=float(r["total"]), rank_reason=list(r["reasons"]),
            syndrome_id=syndrome.syndrome_id, syndrome_name=syndrome.name,
        ))
    return out[:top_k]
```

与现有索引路径填充的字段完全一致，`check_formula` 与 `compose` 不用改。

**Step 4: 跑通**

```bash
uv run python -m unittest tests.test_graph_retrieve -v
```
Expected: `OK (2 tests)`。

**Step 5: 提交**

```bash
git add agent/graph_kb.py agent/rerank.py tests/test_graph_retrieve.py
git commit -m "feat(graph): MATCHES 关系下推检索，BM25 明确不可用"
```

---

### Task 6: `backend` 开关接入

**Files:**
- Modify: `agent/pipeline.py:81-95`、`agent/pipeline.py:160-168`、`main.py:28-42`、`main.py:75-82`
- Create: `tests/test_graph_pipeline.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_pipeline.py
import os
import unittest
from agent.pipeline import run
from agent.graph_kb import GraphKnowledge, GraphCorpus


class TestBackendSwitch(unittest.TestCase):
    TEXT = "胃脘隐痛，喜温喜按，手脚凉，大便稀"

    def test_default_backend_unchanged(self):
        r = run(self.TEXT)
        self.assertFalse(any("图谱后端" in t for t in r.trace))
        self.assertEqual(sum(1 for x in r.recommendations
                             if x.formula.source_kind == "ancient"), 2)

    def test_graph_backend_requires_credentials(self):
        if os.environ.get("NEO4J_PASSWORD"):
            self.skipTest("本机已配置凭据")
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "NEO4J_PASSWORD"):
                run(self.TEXT, backend="graph")

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            run(self.TEXT, backend="oracle")
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_pipeline -v
```
Expected: `FAIL` — `run() got an unexpected keyword argument 'backend'`。

**Step 3: 最小实现**

`agent/pipeline.py`：

```python
def run(..., backend: str = "json") -> DiagnosisResult:
    if backend not in ("json", "graph"):
        raise ValueError(f"未知 backend: {backend}")
    if backend == "graph":
        from .graph_kb import GraphKnowledge, GraphCorpus
        kb, corpus = GraphKnowledge(), GraphCorpus()   # _graph_backend 由构造器设置
    else:
        kb = kb or _resources()[0]
        corpus = corpus or _resources()[1]
```

注意：`kb`/`corpus` 参数在 `backend="graph"` 时被覆盖，文档里说明这一优先级。
`main.py` 加 `--backend json|graph`（默认 `json`），传给 `run(...)`。
图不可达 / 认证失败时 `GraphKnowledge()` 构造即抛错，**不静默切回 JSON**；错误信息由 `_driver()` 给出，不含密码。

**Step 4: 跑通**

```bash
uv run python -m unittest tests.test_graph_pipeline -v
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --trace | head -6
```
Expected: `OK (3 tests)`；默认输出仍显示"使用离线静态索引"。

**Step 5: 提交**

```bash
git add agent/pipeline.py main.py tests/test_graph_pipeline.py
git commit -m "feat(graph): run(backend=...) 与 --backend 开关，默认 json 不变"
```

---

### Task 7: 等价校验与报告（L3）

**Files:**
- Create: `graph/verify_equivalence.py`、`graph/query_examples.cypher`、`graph/EQUIVALENCE_REPORT.md`、`tests/test_graph_equivalence.py`

**Step 1: 写失败测试**

```python
# tests/test_graph_equivalence.py
import unittest
from graph.verify_equivalence import diff_result, BACKEND_TRACE_MARKERS


class TestDiff(unittest.TestCase):
    def test_markers_normalized(self):
        a = {"trace": ["归一得到 3 个症状", "古籍方：使用离线静态索引（语义+词面+组成三路融合）"]}
        b = {"trace": ["归一得到 3 个症状", "古籍方：使用图谱后端（MATCHES 关系 Cypher 检索）"]}
        self.assertEqual(diff_result(a, b), [])

    def test_real_difference_detected(self):
        a = {"trace": ["归退得到 3 个症状"], "top": "S-05"}
        b = {"trace": ["归一得到 3 个症状"], "top": "S-05"}
        self.assertTrue(diff_result(a, b))

    def test_marker_whitelist_is_closed(self):
        self.assertEqual(len(BACKEND_TRACE_MARKERS), 2)
```

**Step 2: 跑出失败**

```bash
uv run python -m unittest tests.test_graph_equivalence -v
```
Expected: `FAIL` — `graph.verify_equivalence` 不存在。

**Step 3: 最小实现**

`graph/verify_equivalence.py`：

```python
BACKEND_TRACE_MARKERS = ("使用离线静态索引", "使用图谱后端")


def normalize_result(r) -> dict:
    """DiagnosisResult -> 可比 dict；只归一化后端标记行，白名单封闭不可扩充。"""
    return {
        "halted": r.halted,
        "red_flags": r.red_flags,
        "hits": [(h.atom_id, h.source, h.confidence) for h in r.hits],
        "top": (r.top.syndrome_id, r.top.tier, r.top.score) if r.top else None,
        "candidates": [(c.syndrome_id, c.tier, round(c.score, 6))
                       for c in r.candidates],
        "recommendations": [
            (x.formula.name, x.formula.source_kind, tuple(x.formula.composition),
             x.formula.local_source, x.safety.action if x.safety else None,
             x.disabled_reason, tuple(x.formula.rank_reason))
            for x in r.recommendations
        ],
        "advice": (r.advice.patient, r.advice.clinician),
        "trace": [t for t in r.trace if not any(m in t for m in BACKEND_TRACE_MARKERS)],
    }


def diff_result(a: dict, b: dict) -> list[str]:
    return [k for k in set(a) | set(b) if a.get(k) != b.get(k)]


def main():
    """55 例双跑逐字段 diff + 内存/延迟对比，写 graph/EQUIVALENCE_REPORT.md。"""
```

`main()` 逐例 `run(text=..., clicked=..., backend="json")` 与 `backend="graph"`，
`diff_result` 非空即记入失败清单并返回非零退出码；用 `tracemalloc` 测两后端
常驻内存增量、`time.perf_counter` 测单次 `run()` 与佐证子步骤耗时。
**图谱后端不得加载 `knowledge/*.json` 与 `.cache/corpus.jsonl`**，否则内存对比无意义。
报告如实写数字，不美化；附 2–3 条 `query_examples.cypher` 演示（明确标注"原型演示，不是等价性证明"）。

**Step 4: 跑通**

```bash
uv run python -m unittest tests.test_graph_equivalence -v
NEO4J_PASSWORD=... uv run python graph/verify_equivalence.py
```
Expected: `OK (3 tests)`；报告生成，55 例 diff 全为空。

**Step 5: 提交**

```bash
git add graph/verify_equivalence.py graph/query_examples.cypher graph/EQUIVALENCE_REPORT.md tests/test_graph_equivalence.py
git commit -m "feat(graph): 55 例逐字段等价校验与内存/延迟报告"
```

---

### Task 8: 全量回归与文档收尾

**Files:**
- Modify: `README.md`、`.workbuddy/memory/2026-11-14.md`
- 无新代码

**Step 1: 写失败检查**（把验收口径写成可执行断言，见 `tests/test_graph_regression.py`）

```python
# tests/test_graph_regression.py
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestDeliverables(unittest.TestCase):
    def test_all_artifacts_present(self):
        for rel in ("graph/snapshot/manifest.json", "graph/export_snapshot.py",
                    "graph/import_to_neo4j.py", "graph/verify_equivalence.py",
                    "graph/schema.cypher", "graph/EQUIVALENCE_REPORT.md",
                    "graph/README.md", "agent/graph_kb.py"):
            self.assertTrue((ROOT / rel).exists(), rel)

    def test_no_secret_in_repo(self):
        import os
        pwd = os.environ.get("NEO4J_PASSWORD")
        if not pwd:
            self.skipTest("未设置密码")
        for p in ROOT.rglob("*"):
            if p.is_file() and ".git" not in p.parts and p.suffix in (".py", ".md", ".json", ".cypher"):
                self.assertNotIn(pwd, p.read_text(encoding="utf-8", errors="ignore"), str(p))
```

**Step 2: 跑出失败**（报告文件未生成前会红）

**Step 3: 补 README 章节**

新增「知识图谱后端（原型验证）」小节：三步重放命令、`--backend graph` 用法、
`NEO4J_PASSWORD` / `NEO4J_URI`、BM25 边界、以及**原型参数不等于实际作品参数**的声明。
工作日志追加实施结论（数字、提交号、遗留）。

**Step 4: 全量回归**

```bash
uv run python -m unittest discover -s tests -t . 2>&1 | grep -E "^Ran|^OK|FAILED"
uv run python etl/smoke_test.py 2>&1 | tail -1
uv run python eval/run_eval.py 2>&1 | sed -n '/完整链路/p'
uv run python etl/validate_knowledge.py 2>&1 | grep -E "^ERR [0-9]"
uv run python main.py "胃脘隐痛，喜温喜按，手脚凉，大便稀" --trace 2>&1 | grep "古籍方"
```
Expected: 测试全绿（含新增图谱用例，无图环境自动 skip）、冒烟 PASS、
完整链路 51/51 与裕度 0.207、`ERR 0`、默认仍显示"使用离线静态索引"。

**Step 5: 提交**

```bash
git add -A && git commit -m "docs(graph): README 与工作日志收尾，全量回归通过"
```

---

## 全量回归清单（每个任务结束都要跑）

| 检查 | 命令 | 期望 |
|---|---|---|
| 测试 | `uv run python -m unittest discover -s tests -t .` | 全绿；无图环境图谱用例 skip |
| 冒烟 | `uv run python etl/smoke_test.py` | PASS |
| 评测 | `uv run python eval/run_eval.py` | 51/51、裕度 0.207 |
| 校验器 | `uv run python etl/validate_knowledge.py` | ERR 0 |
| 默认行为 | `uv run python main.py "<典型输入>" --trace` | 仍走静态索引、古籍同类方 2 首 |
| 冻结标注 | `git diff --stat eval/ancient_relevance.jsonl` | 无变化（230 条不重判） |

## 执行方式

计划按 **Subagent-Driven（本会话逐任务推进、任务间复核）** 执行：每个任务独立提交、跑全量回归，便于随时停下检查。若你希望改为独立会话批量执行，可在新会话用 `@superpowers:executing-plans` 打开本计划文件按检查点推进。

> 说明：本环境此前未安装 `superpowers:executing-plans` / `superpowers:subagent-driven-development`，实施时按上述 TDD 步骤在本会话逐任务执行，不依赖这两个子技能。

## 实施纪律

- 不改 `normalize` / `diagnose` / `safety` / `compose` 的算法逻辑
- 不改默认 `backend="json"` 的任何行为；新增依赖在默认路径下**不导入**
- 所有标签 `TCM_` 前缀；导入清空只删自己的标签
- 密码只从环境变量读，任何文件/日志/报告都不得出现
- `trace` 白名单只允许两条后端标记，出现任何其他差异视为实现缺陷，修正实现而非放宽比对
- `.cache/` 仍不入库；可复现性由 `graph/snapshot/` 承担
