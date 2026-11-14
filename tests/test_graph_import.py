"""L2 导入的契约测试与集成测试。

默认只跑纯逻辑契约（毫秒级）；真实导入集成用环境变量开启：
    TCM_GRAPH_INTEGRATION=1 uv run python -m unittest tests.test_graph_import -v
这样日常全量回归不会被 2.8 万节点的重导拖慢。
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "graph" / "snapshot"
INTEGRATION = os.environ.get("TCM_GRAPH_INTEGRATION") == "1"


def _graph_ready() -> bool:
    if not os.environ.get("NEO4J_PASSWORD"):
        return False
    try:
        from agent.graph_kb import cypher
        cypher("RETURN 1 AS ok")
        return True
    except Exception:
        return False


class TestImportContract(unittest.TestCase):
    """不连图也能跑的确定性契约。"""

    def test_manifest_mismatch_rejected(self):
        from graph.import_to_neo4j import import_all
        with patch("graph.import_to_neo4j._check_manifest", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                import_all(SNAP)

    def test_check_manifest_accepts_current_snapshot(self):
        from graph.import_to_neo4j import _check_manifest
        self.assertTrue(_check_manifest(SNAP))

    def test_snapshot_row_counts_match_manifest(self):
        from graph.import_to_neo4j import TABLE_FOR_COUNT
        m = json.loads((SNAP / "manifest.json").read_text(encoding="utf-8"))
        for key, fname in TABLE_FOR_COUNT.items():
            n = sum(1 for l in (SNAP / fname).read_text(encoding="utf-8").splitlines()
                    if l.strip())
            self.assertEqual(n, m["counts"][key], key)


@unittest.skipUnless(INTEGRATION and _graph_ready(),
                     "需 TCM_GRAPH_INTEGRATION=1 且 Neo4j 可达")
class TestImportIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from graph.import_to_neo4j import import_all
        cls.stats = import_all(SNAP)

    def test_expected_counts(self):
        from agent.graph_kb import cypher
        self.assertEqual(
            cypher("MATCH (f:TCM_Formula) RETURN count(f) AS c")[0]["c"], 20989)
        self.assertEqual(
            cypher("MATCH (n:TCM_Source) RETURN count(n) AS c")[0]["c"], 6089)
        # 源数据「谷芽」有两条重复记录，MERGE 去重后为 706 个节点
        self.assertEqual(
            cypher("MATCH (n:TCM_Herb) RETURN count(n) AS c")[0]["c"], 706)
        self.assertEqual(
            cypher("MATCH ()-[r:TCM_MATCHES]->() RETURN count(r) AS c")[0]["c"], expect)
        # 92437 行去掉 12 个重复(方,药)对
        self.assertEqual(
            cypher("MATCH ()-[r:TCM_CONTAINS]->() RETURN count(r) AS c")[0]["c"], 92425)
        import json
        from pathlib import Path
        idx = json.loads((Path(__file__).resolve().parent.parent
                          / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))
        expect = sum(1 for v in idx["syndromes"].values()
                     for c in v["candidates"] if c.get("strong"))
        self.assertEqual(
            cypher("MATCH ()-[r:TCM_MATCHES]->() RETURN count(r) AS c")[0]["c"], expect)
        self.assertEqual(
            cypher("MATCH ()-[r:TCM_CANDIDATE_FOR]->() RETURN count(r) AS c")[0]["c"],
            sum(len(v["candidates"]) for v in idx["syndromes"].values()) - expect)

    def test_import_idempotent(self):
        from graph.import_to_neo4j import import_all
        from agent.graph_kb import cypher
        stats = import_all(SNAP)
        self.assertEqual(stats, self.stats)
        self.assertEqual(
            cypher("MATCH (f:TCM_Formula) RETURN count(f) AS c")[0]["c"], 20989)

    def test_meta_roundtrip(self):
        from agent.graph_kb import cypher
        rows = cypher("MATCH (m:TCM_Meta {key:'l1'}) RETURN m.payload AS p")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(json.loads(rows[0]["p"])["symptoms"]), 95)


if __name__ == "__main__":
    unittest.main()
