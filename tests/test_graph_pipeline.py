"""backend 开关：默认零变化、非法值拒绝、缺凭据明确报错、图谱路线可跑通。"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from agent.pipeline import run

TEXT = "胃脘隐痛，喜温喜按，手脚凉，大便稀"


def _graph_ready() -> bool:
    if not os.environ.get("NEO4J_PASSWORD"):
        return False
    try:
        from agent.graph_kb import cypher
        return cypher("MATCH (m:TCM_Meta) RETURN count(m) AS c")[0]["c"] == 5
    except Exception:
        return False


class TestBackendSwitch(unittest.TestCase):
    def test_default_backend_unchanged(self):
        r = run(TEXT)
        self.assertFalse(any("图谱后端" in t for t in r.trace))
        self.assertTrue(any("离线静态索引" in t for t in r.trace))
        self.assertEqual(
            sum(1 for x in r.recommendations
                if x.formula.source_kind == "ancient"), 2)

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            run(TEXT, backend="oracle")

    def test_graph_backend_requires_credentials(self):
        """即使 driver 单例已缓存，缺凭据也必须明确报错。"""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "NEO4J_PASSWORD"):
                run(TEXT, backend="graph")

    @unittest.skipUnless(_graph_ready(), "需 NEO4J_PASSWORD 且已导入 Meta")
    def test_graph_backend_runs(self):
        r = run(TEXT, backend="graph")
        self.assertTrue(any("图谱后端" in t for t in r.trace))
        self.assertGreater(len(r.recommendations), 0)
        self.assertEqual(
            sum(1 for x in r.recommendations
                if x.formula.source_kind == "ancient"), 2)

    @unittest.skipUnless(_graph_ready(), "需 NEO4J_PASSWORD 且已导入 Meta")
    def test_both_backends_same_top_syndrome(self):
        a, b = run(TEXT), run(TEXT, backend="graph")
        self.assertEqual(a.top.syndrome_id, b.top.syndrome_id)
        self.assertEqual(
            [x.formula.name for x in a.recommendations],
            [x.formula.name for x in b.recommendations],
        )


if __name__ == "__main__":
    unittest.main()
