"""图谱后端基础契约：依赖可用、凭据不落盘、连接串默认值。"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestGraphDriver(unittest.TestCase):
    def test_driver_importable(self):
        self.assertIsNotNone(importlib.util.find_spec("neo4j"))

    def test_password_never_in_source(self):
        pwd = os.environ.get("NEO4J_PASSWORD")
        if not pwd:
            self.skipTest("未设置 NEO4J_PASSWORD")
        for p in list((ROOT / "graph").rglob("*.py")) + list((ROOT / "agent").glob("*.py")):
            self.assertNotIn(pwd, p.read_text(encoding="utf-8"), str(p))

    def test_uri_default(self):
        from agent.graph_kb import DEFAULT_URI
        self.assertEqual(DEFAULT_URI, "bolt://localhost:7687")


if __name__ == "__main__":
    unittest.main()
