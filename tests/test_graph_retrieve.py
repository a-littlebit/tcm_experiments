"""图谱佐证检索与静态索引的逐条等价测试。"""

from __future__ import annotations

import os
import unittest

from agent.ancient_index import load_index


def _graph_ready() -> bool:
    if not os.environ.get("NEO4J_PASSWORD"):
        return False
    try:
        from agent.graph_kb import cypher
        import json
        from pathlib import Path
        idx = json.loads((Path(__file__).resolve().parent.parent
                          / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))
        expect = sum(1 for v in idx["syndromes"].values()
                     for c in v["candidates"] if c.get("strong"))
        return cypher("MATCH ()-[r:TCM_MATCHES]->() RETURN count(r) AS c")[0]["c"] == expect
    except Exception:
        return False


@unittest.skipUnless(_graph_ready(), "需 NEO4J_PASSWORD 且已导入与静态索引一致的 MATCHES")
class TestGraphRetrieve(unittest.TestCase):
    def setUp(self):
        self.idx, st = load_index()
        if self.idx is None:
            self.skipTest("静态索引未构建")

    def test_matches_topn_equivalent(self):
        from agent.graph_kb import graph_ancient_candidates
        for sid in sorted(self.idx["syndromes"]):
            a = [c["name"] for c in self.idx["syndromes"][sid]["candidates"][:5]]
            b = [c["name"] for c in graph_ancient_candidates(sid)[:5]]
            self.assertEqual(a, b, sid)

    def test_matches_fields_complete(self):
        from agent.graph_kb import graph_ancient_candidates
        r = graph_ancient_candidates("S-01")[0]
        for k in ("name", "composition", "source", "usage", "authority",
                  "function", "total", "reasons"):
            self.assertIn(k, r)
        self.assertIsInstance(r["reasons"], list)
        self.assertGreater(len(r["composition"]), 0)

    def test_search_not_supported(self):
        from agent.graph_kb import GraphCorpus
        with self.assertRaises(NotImplementedError):
            GraphCorpus().search(["胃脘"], top_k=5)

    def test_corpus_available(self):
        from agent.graph_kb import GraphCorpus
        self.assertTrue(GraphCorpus().available)


if __name__ == "__main__":
    unittest.main()
