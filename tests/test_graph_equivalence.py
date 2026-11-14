"""等价 diff 逻辑的单元测试（不依赖图库）。"""

from __future__ import annotations

import unittest

from graph.verify_equivalence import BACKEND_TRACE_MARKERS, diff_result, normalize_result


class TestDiff(unittest.TestCase):
    def test_markers_normalized(self):
        a = {"trace": ["归一得到 3 个症状",
                       "古籍方：使用离线静态索引（语义+词面+组成三路融合）"]}
        b = {"trace": ["归一得到 3 个症状",
                       "古籍方：使用图谱后端（MATCHES 关系 Cypher 检索）"]}
        self.assertEqual(diff_result(a, b), [])

    def test_real_difference_detected(self):
        a = {"trace": ["归退得到 3 个症状"], "top": "S-05"}
        b = {"trace": ["归一得到 3 个症状"], "top": "S-05"}
        self.assertEqual(diff_result(a, b), ["trace"])

    def test_marker_whitelist_is_closed(self):
        self.assertEqual(len(BACKEND_TRACE_MARKERS), 2)

    def test_normalize_result_handles_empty_advice(self):
        from agent.pipeline import run
        r = normalize_result(run(""))
        self.assertIn("advice", r)
        self.assertIsInstance(r["trace"], list)


if __name__ == "__main__":
    unittest.main()
