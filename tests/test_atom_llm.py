"""LLM 仲裁层的校验逻辑测试（不联网）。

`arbitrate()` 里真正决定质量的是 `_validate()` 的五道关：
闭集、span 回原文、分句归属、否定、每分句配额。
这些必须确定性可测，否则模型一换、prompt 一改就无法回归。
"""

from __future__ import annotations

import json
import unittest

from agent.atom_llm import MAX_PER_CLAUSE, _validate, unresolved_clauses
from agent.models import SymptomHit
from agent.store import load_knowledge


def _hit(atom_id: str, name: str, span: tuple[int, int]) -> SymptomHit:
    return SymptomHit(atom_id=atom_id, name=name, source="text",
                      confidence=1.0, match="exact", span=span)


class ValidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def _targets(self, text: str) -> list[tuple[int, int]]:
        return [(0, len(text))]

    def test_accepts_valid_item(self) -> None:
        text = "胸口火辣辣"
        out, status = _validate(
            json.dumps([{"atom_id": "L1-S032", "span": "胸口火辣辣"}]),
            text, self._targets(text), self.kb, set())
        self.assertEqual([h.atom_id for h in out], ["L1-S032"])
        self.assertEqual(out[0].match, "llm")
        self.assertTrue(status.startswith("ok:1"))

    def test_drops_span_not_in_text(self) -> None:
        """幻觉 span：原文里没有这段字，必须丢弃。"""
        text = "胸口火辣辣"
        out, _ = _validate(
            json.dumps([{"atom_id": "L1-S032", "span": "胸口灼热"}]),
            text, self._targets(text), self.kb, set())
        self.assertEqual(out, [])

    def test_drops_unknown_atom(self) -> None:
        text = "胸口火辣辣"
        out, _ = _validate(
            json.dumps([{"atom_id": "L1-S999", "span": "胸口火辣辣"}]),
            text, self._targets(text), self.kb, set())
        self.assertEqual(out, [])

    def test_drops_negated_span(self) -> None:
        text = "我不反酸"
        out, _ = _validate(
            json.dumps([{"atom_id": "L1-S025", "span": "反酸"}]),
            text, self._targets(text), self.kb, set())
        self.assertEqual(out, [])

    def test_drops_already_known_atom(self) -> None:
        text = "胸口火辣辣"
        out, _ = _validate(
            json.dumps([{"atom_id": "L1-S032", "span": "胸口火辣辣"}]),
            text, self._targets(text), self.kb, {"L1-S032"})
        self.assertEqual(out, [])

    def test_drops_span_outside_target_clause(self) -> None:
        """span 落在别的分句里，不能算到被判定分句头上。"""
        text = "胸口火辣辣，大便干"
        targets = [(6, 9)]              # 只有「大便干」
        out, _ = _validate(
            json.dumps([{"atom_id": "L1-S032", "span": "胸口火辣辣"}]),
            text, targets, self.kb, set())
        self.assertEqual(out, [])

    def test_caps_items_per_clause(self) -> None:
        text = "胃胀还打嗝反酸"
        items = [
            {"atom_id": "L1-S002", "span": "胃胀"},
            {"atom_id": "L1-S010", "span": "打嗝"},
            {"atom_id": "L1-S025", "span": "反酸"},
            {"atom_id": "L1-S026", "span": "胃胀还"},
        ]
        out, _ = _validate(json.dumps(items), text, self._targets(text), self.kb, set())
        self.assertEqual(len(out), MAX_PER_CLAUSE)

    def test_bad_json_returns_empty(self) -> None:
        text = "胸口火辣辣"
        out, status = _validate("不是 JSON", text, self._targets(text), self.kb, set())
        self.assertEqual(out, [])
        self.assertTrue(status.startswith("reject:"))

    def test_fenced_json_is_accepted(self) -> None:
        text = "胸口火辣辣"
        raw = "```json\n" + json.dumps([{"atom_id": "L1-S032", "span": "胸口火辣辣"}]) + "\n```"
        out, _ = _validate(raw, text, self._targets(text), self.kb, set())
        self.assertEqual(len(out), 1)


class UnresolvedClausesTest(unittest.TestCase):
    def test_returns_only_clauses_without_hits(self) -> None:
        text = "胸口火辣辣，大便干"
        hits = [_hit("L1-S026", "大便干结", (6, 9))]
        self.assertEqual(unresolved_clauses(text, hits), [(0, 5)])

    def test_all_covered_returns_empty(self) -> None:
        text = "大便干"
        hits = [_hit("L1-S026", "大便干结", (0, 3))]
        self.assertEqual(unresolved_clauses(text, hits), [])


if __name__ == "__main__":
    unittest.main()
