"""LLM 仲裁层的校验逻辑测试（不联网）。

真正的质量由 `_validate()` 决定，它的五道关必须确定性可测：
闭集 / span 回原文 / 分句归属 / 否定 / 每分句配额。
模型一换、prompt 一改，这层不许跟着漂。
"""

from __future__ import annotations

import json
import unittest

from agent.atom_llm import MAX_PER_CLAUSE, _validate
from agent.store import load_knowledge


class ValidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def _t(self, text: str) -> list[tuple[int, int]]:
        return [(0, len(text))]

    def _run(self, items, text, allowed=None):
        return _validate(json.dumps(items, ensure_ascii=False), text,
                         self._t(text), self.kb, allowed)

    def test_accepts_valid_item(self) -> None:
        out, status = self._run([{"atom": "烧心", "span": "胸口火辣辣"}], "胸口火辣辣")
        self.assertEqual([h.atom_id for h in out], ["L1-S032"])
        self.assertEqual(out[0].match, "llm")
        self.assertTrue(status.startswith("ok:1"))

    def test_rejects_unknown_name(self) -> None:
        out, status = self._run([{"atom": "心中烦郁", "span": "胸口火辣辣"}], "胸口火辣辣")
        self.assertEqual(out, [])
        self.assertIn("unknown_name:1", status)

    def test_rejects_out_of_scope(self) -> None:
        """名称在库里、但不在本次清单里 —— 与「编造名称」是两回事。"""
        out, status = self._run([{"atom": "烧心", "span": "胸口火辣辣"}],
                                "胸口火辣辣", allowed={"纳呆"})
        self.assertEqual(out, [])
        self.assertIn("out_of_scope:1", status)

    def test_rejects_bad_span(self) -> None:
        out, status = self._run([{"atom": "烧心", "span": "胸口灼热"}], "胸口火辣辣")
        self.assertEqual(out, [])
        self.assertIn("bad_span:1", status)

    def test_rejects_negated(self) -> None:
        out, status = self._run([{"atom": "反酸", "span": "反酸"}], "我不反酸")
        self.assertEqual(out, [])
        self.assertIn("negated:1", status)

    def test_rejects_span_outside_clause(self) -> None:
        text = "胸口火辣辣，大便干"
        out, status = _validate(
            json.dumps([{"atom": "烧心", "span": "胸口火辣辣"}], ensure_ascii=False),
            text, [(6, 9)], self.kb, None)
        self.assertEqual(out, [])
        self.assertIn("outer_clause:1", status)

    def test_caps_items_per_clause(self) -> None:
        text = "胃胀还打嗝反酸"
        items = [
            {"atom": "胃脘胀满", "span": "胃胀"},
            {"atom": "嗳气", "span": "打嗝"},
            {"atom": "反酸", "span": "反酸"},
            {"atom": "口干", "span": "胃胀还"},
        ]
        out, status = self._run(items, text)
        self.assertEqual(len(out), MAX_PER_CLAUSE)
        self.assertIn("over_quota:1", status)

    def test_dedupes_same_atom(self) -> None:
        out, status = self._run(
            [{"atom": "烧心", "span": "胸口火辣辣"},
             {"atom": "烧心", "span": "胸口火辣辣"}], "胸口火辣辣")
        self.assertEqual(len(out), 1)
        self.assertIn("duplicate:1", status)

    def test_bad_json(self) -> None:
        out, status = _validate("不是 JSON", "胸口火辣辣",
                                self._t("胸口火辣辣"), self.kb, None)
        self.assertEqual(out, [])
        self.assertEqual(status, "reject:json")

    def test_fenced_json(self) -> None:
        raw = "```json\n" + json.dumps([{"atom": "烧心", "span": "胸口火辣辣"}],
                                       ensure_ascii=False) + "\n```"
        out, _ = _validate(raw, "胸口火辣辣", self._t("胸口火辣辣"), self.kb, None)
        self.assertEqual(len(out), 1)

    def test_multi_error_counting(self) -> None:
        """三类错误同时出现时要分别计数，不能混成一个数。"""
        text = "胸口火辣辣"
        items = [{"atom": "不存在的症状", "span": "胸口"},
                 {"atom": "烧心", "span": "原文没有"},
                 {"atom": "嗳气", "span": "火辣辣"}]
        out, status = self._run(items, text, allowed={"烧心"})
        self.assertEqual(out, [])
        self.assertIn("unknown_name:1", status)
        self.assertIn("bad_span:1", status)
        self.assertIn("out_of_scope:1", status)


if __name__ == "__main__":
    unittest.main()
