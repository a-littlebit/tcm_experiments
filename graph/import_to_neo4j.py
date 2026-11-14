"""L2：把入库快照幂等导入 Neo4j（只读 L1，不需要源数据 / GPU / 模型）。

    uv run python -c "from graph.import_to_neo4j import import_all; from pathlib import Path; import_all(Path('graph/snapshot'))"

所有标签统一 TCM_ 前缀；清空时只删自己的标签，不动本机图库中其他数据。
设计见 docs/superpowers/specs/2026-11-14-neo4j-migration-design.md §8、§11。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agent.graph_kb import ROOT, _driver

SCHEMA_VERSION = 1
BATCH = 5000

# 表名 -> (标签, 主键)
NODE_TABLES = {
    "syndrome": ("TCM_Syndrome", "syndrome_id"),
    "atom": ("TCM_Atom", "atom_id"),
    "herb": ("TCM_Herb", "name"),
    "formula": ("TCM_Formula", "formula_id"),
    "source": ("TCM_Source", "source_id"),
    "guide_formula": ("TCM_GuideFormula", "gf_id"),
    "meta": ("TCM_Meta", "key"),
}

EDGE_QUERIES = {
    "contains": """
        UNWIND $rows AS row
        MATCH (f:TCM_Formula {formula_id: row.formula_id})
        MATCH (h:TCM_Herb {name: row.herb_name})
        MERGE (f)-[r:TCM_CONTAINS]->(h)
        SET r.raw_name = row.raw_name
    """,
    "sourced_from": """
        UNWIND $rows AS row
        MATCH (f:TCM_Formula {formula_id: row.formula_id})
        MATCH (s:TCM_Source {source_id: row.source_id})
        MERGE (f)-[:TCM_SOURCED_FROM]->(s)
    """,
    "matches": """
        UNWIND $rows AS row
        MATCH (s:TCM_Syndrome {syndrome_id: row.syndrome_id})
        MATCH (f:TCM_Formula {formula_id: row.formula_id})
        MERGE (s)-[m:TCM_MATCHES]->(f)
        SET m.rank=row.rank, m.sem=row.sem, m.lex=row.lex, m.comp=row.comp,
            m.auth=row.auth, m.total=row.total, m.reasons=row.reasons,
            m.name=row.name, m.function=row.function,
            m.composition=row.composition, m.source=row.source,
            m.usage=row.usage, m.authority=row.authority,
            m.evidence=row.evidence
    """,
    "candidates": """
        UNWIND $rows AS row
        MATCH (s:TCM_Syndrome {syndrome_id: row.syndrome_id})
        MATCH (f:TCM_Formula {formula_id: row.formula_id})
        MERGE (s)-[c:TCM_CANDIDATE_FOR]->(f)
        SET c.rank=row.rank, c.total=row.total, c.name=row.name,
            c.function=row.function, c.composition=row.composition,
            c.source=row.source, c.usage=row.usage,
            c.authority=row.authority, c.reasons=row.reasons,
            c.sem=row.sem, c.lex=row.lex, c.comp=row.comp,
            c.auth=row.auth, c.evidence=row.evidence
    """,
    "criterion": """
        UNWIND $rows AS row
        MATCH (s:TCM_Syndrome {syndrome_id: row.syndrome_id})
        MATCH (a:TCM_Atom {atom_id: row.atom_id})
        MERGE (s)-[r:TCM_HAS_CRITERION]->(a)
        SET r.no=row.no, r.tier=row.tier, r.src=row.src,
            r.alternatives=row.alternatives, r.modifiers=row.modifiers
    """,
    "recommends": """
        UNWIND $rows AS row
        MATCH (s:TCM_Syndrome {syndrome_id: row.syndrome_id})
        MATCH (g:TCM_GuideFormula {gf_id: row.gf_id})
        MERGE (s)-[:TCM_RECOMMENDS]->(g)
    """,
    "incompatible": """
        UNWIND $rows AS row
        MATCH (a:TCM_Herb) WHERE a.name = row.herb_a OR row.herb_a IN a.aliases
        MATCH (b:TCM_Herb) WHERE b.name = row.herb_b OR row.herb_b IN b.aliases
        MERGE (a)-[r:TCM_INCOMPATIBLE_WITH]->(b)
        SET r.rule_id = row.rule_id
    """,
    "antagonizes": """
        UNWIND $rows AS row
        MATCH (a:TCM_Herb) WHERE a.name = row.herb_a OR row.herb_a IN a.aliases
        MATCH (b:TCM_Herb) WHERE b.name = row.herb_b OR row.herb_b IN b.aliases
        MERGE (a)-[r:TCM_ANTAGONIZES]->(b)
        SET r.rule_id = row.rule_id
    """,
}

TABLE_FOR_COUNT = {
    "syndrome": "nodes_syndrome.jsonl", "atom": "nodes_atom.jsonl",
    "herb": "nodes_herb.jsonl", "formula": "nodes_formula.jsonl",
    "source": "nodes_source.jsonl", "guide_formula": "nodes_guide_formula.jsonl",
    "meta": "nodes_meta.jsonl", "contains": "edges_contains.jsonl",
    "sourced_from": "edges_sourced_from.jsonl", "matches": "edges_matches.jsonl",
    "criterion": "edges_criterion.jsonl", "recommends": "edges_recommends.jsonl",
    "incompatible": "edges_incompatible.jsonl", "antagonizes": "edges_antagonizes.jsonl",
}


def _check_manifest(snap: Path) -> bool:
    """校验快照自身完整性；源文件不存在时跳过源哈希（重放不依赖源）。"""
    p = snap / "manifest.json"
    if not p.exists():
        return False
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("schema_version") != SCHEMA_VERSION:
        return False
    for key, fname in TABLE_FOR_COUNT.items():
        f = snap / fname
        if not f.exists():
            return False
        n = sum(1 for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
        if n != m["counts"].get(key):
            return False
    # 源哈希是溯源信息：源存在则校验漂移，源不存在（clone 后未重建 .cache）则跳过。
    for rel, digest in m.get("source_hashes", {}).items():
        src = ROOT / rel
        if src.exists() and hashlib.sha256(src.read_bytes()).hexdigest()[:16] != digest:
            return False
    return True


def _clean(value):
    """Neo4j 属性不接受嵌套 map；list-of-scalars 保留，其余序列化为 JSON 文本。"""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, list):
        if all(not isinstance(x, (dict, list)) for x in value):
            return value
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _batched(path: Path):
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append({k: _clean(v) for k, v in json.loads(line).items()})
        if len(rows) >= BATCH:
            yield rows
            rows = []
    if rows:
        yield rows


def _exec(query: str, **params):
    """每条语句用独立 session。

    Neo4j 4.2.1 返回旧格式 bookmark（FB:...），driver 6.4.1 在同一 session
    连续自动提交事务时把它回传服务器会触发 InvalidBookmark；实测独立 session
    与单个显式事务均可规避。此处选独立 session（driver 仍复用，开销很小）。
    """
    with _driver().session() as s:
        s.run(query, **params).consume()


def _scalar(query: str, key: str = "c"):
    with _driver().session() as s:
        rec = s.run(query).single()
        return rec[key] if rec else 0


def import_all(snap: Path) -> dict:
    """清空 TCM_ 子图后按节点 -> 边的顺序重建；可重复调用。"""
    if not _check_manifest(snap):
        raise RuntimeError(
            "manifest 校验失败（快照行数/版本不符或源文件已漂移），请重跑 export_snapshot.py"
        )
    snap = Path(snap)

    # 1. 约束与索引
    for line in (ROOT / "graph" / "schema.cypher").read_text(encoding="utf-8").splitlines():
        q = line.strip()
        if q and not q.startswith("//"):
            _exec(q.rstrip(";"))

    # 2. 分批清空，只删 TCM_ 前缀标签
    where = "MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'TCM_')"
    while True:
        left = _scalar(f"{where} RETURN count(n) AS c")
        if not left:
            break
        _exec(f"{where} WITH n LIMIT 10000 DETACH DELETE n")

    # 3. 节点
    for name, (label, key) in NODE_TABLES.items():
        query = (f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.{key}}}) "
                 "SET n += row")
        for rows in _batched(snap / f"nodes_{name}.jsonl"):
            _exec(query, rows=rows)

    # 4. 边
    for name, query in EDGE_QUERIES.items():
        for rows in _batched(snap / f"edges_{name}.jsonl"):
            _exec(query, rows=rows)

    return {
        "formula": _scalar("MATCH (f:TCM_Formula) RETURN count(f) AS c"),
        "source": _scalar("MATCH (n:TCM_Source) RETURN count(n) AS c"),
        "herb": _scalar("MATCH (n:TCM_Herb) RETURN count(n) AS c"),
        "matches": _scalar("MATCH ()-[r:TCM_MATCHES]->() RETURN count(r) AS c"),
        "contains": _scalar("MATCH ()-[r:TCM_CONTAINS]->() RETURN count(r) AS c"),
    }


if __name__ == "__main__":
    print(import_all(ROOT / "graph" / "snapshot"))
