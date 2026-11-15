"""语义召回的可测部分：查询构造、过滤、去重。

向量打分依赖 torch，放在 py310 环境单独验；这里只锁死"不依赖模型"的逻辑，
否则 CI 在 uv 环境会整体 skip，等于没有测试。
"""

from __future__ import annotations

import unittest

from agent.ancient_semantic import build_queries, filter_rows
from agent.models import SymptomHit
from agent.store import load_knowledge


def _hit(atom_id: str, name: str) -> SymptomHit:
    return SymptomHit(atom_id=atom_id, name=name, source="text", confidence=1.0,
                      match="exact")


class BuildQueriesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_raw_query_is_verbatim(self) -> None:
        """原话路必须逐字保留，不许做任何改写。"""
        text = "胃里老是胀鼓鼓的，吃完更明显"
        raw, _ = build_queries(text, [], None, self.kb)
        self.assertEqual(raw, text)

    def test_expanded_query_contains_atom_and_classical_synonym(self) -> None:
        kb = self.kb
        hit = _hit("L1-S002", kb.atom("L1-S002")["name"])
        _, expanded = build_queries("肚子胀", [hit], None, kb)
        self.assertIn(kb.atom("L1-S002")["name"], expanded)
        l2 = kb.atom("L1-S002").get("l2_expansions") or []
        if l2:
            self.assertIn(l2[0], expanded)

    def test_expanded_query_has_cap(self) -> None:
        """扩写词不能无限膨胀，否则一次编码几万字。"""
        kb = self.kb
        hits = [_hit(a, kb.atom(a)["name"]) for a in list(kb.symptoms)[:40]]
        _, expanded = build_queries("x" * 10, hits, None, kb)
        self.assertLessEqual(len(expanded), 400)


class FilterRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_drops_modern_and_food_forms(self) -> None:
        rows = [
            {"name": "养胃颗粒", "composition": ["党参", "白术", "茯苓"]},
            {"name": "干姜粥", "composition": ["干姜", "大米", "水"]},
            {"name": "理中汤", "composition": ["人参", "干姜", "白术", "甘草"]},
        ]
        kept = [r["name"] for r in filter_rows(rows, self.kb)]
        self.assertEqual(kept, ["理中汤"])

    def test_drops_toxic_herbs(self) -> None:
        rows = [{"name": "某汤", "composition": ["马钱子", "甘草", "白术"]}]
        self.assertEqual(filter_rows(rows, self.kb), [])

    def test_drops_too_few_herbs(self) -> None:
        rows = [{"name": "单味方", "composition": ["甘草", "水"]}]
        self.assertEqual(filter_rows(rows, self.kb), [])

    def test_dedupes_same_name_and_source(self) -> None:
        rows = [
            {"name": "理中汤", "source": "《伤寒论》", "composition": ["a", "b", "c"]},
            {"name": "理中汤", "source": "《伤寒论》", "composition": ["a", "b", "c"]},
        ]
        self.assertEqual(len(filter_rows(rows, self.kb)), 1)


class NoLexicalChannelTest(unittest.TestCase):
    """锁住"词面路已移除"，防止以后有人把同源词表加回来。

    理由见规格 §17：词面路用证型治法词做子串匹配，与离线索引 s_lex 同源，
    90.1% 的独有行都在映射索引里，对"挖掘无强映射方"没有增量。
    """

    def test_no_lexical_symbols_left(self) -> None:
        import agent.ancient_semantic as m

        self.assertFalse(hasattr(m, "_lex_terms"))
        self.assertFalse(hasattr(m, "merge_routes"))
        self.assertFalse(hasattr(m, "K_LEX"))
        self.assertFalse(hasattr(m, "K_SEM"))

    def test_queries_do_not_depend_on_syndrome(self) -> None:
        """两路语义查询只看原文与原子，不看判出的证型。"""
        kb = load_knowledge()
        text = "胃里老是胀鼓鼓的，吃完更明显"
        a = build_queries(text, [], None, kb)
        b = build_queries(text, [], type("T", (), {"syndrome_id": "S-99"})(), kb)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
