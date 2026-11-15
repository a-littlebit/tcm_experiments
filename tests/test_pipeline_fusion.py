"""融合步骤的编排契约：开关、降级、只增不删。全部用桩替掉 LLM 与检索。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from agent.fusion import FusionOutcome
from agent.models import FormulaVerdict, ReasoningAudit
from agent.pipeline import run
from agent.store import load_knowledge

TEXT = "胃隐隐地疼，捂着热乎乎的能好些，一吃凉的就加重，手脚总是凉，还老吐清水"

ROWS = [{"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛", "source": "《伤寒论》",
         "composition": ["人参", "干姜", "白术", "甘草"], "usage": "水煎服",
         "sem": 0.81}]


class FusionOffTest(unittest.TestCase):
    def test_default_off_keeps_old_shape(self) -> None:
        res = run(text=TEXT, kb=load_knowledge())
        self.assertEqual(res.semantic_formulas, [])
        self.assertEqual(res.fusion_status, "")
        self.assertIsNone(res.audit)
        self.assertEqual(res.health_advice, [])


class FusionOnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_invalid_downgrades_to_followup(self) -> None:
        """降级档：verdict=invalid → 不出方、转追问、语义方全不输出。"""
        bad = FusionOutcome(audit=ReasoningAudit(verdict="invalid", weakest="遇冷加重"))
        with patch("agent.pipeline.recall", lambda *a, **k: (ROWS, "ok:1")), \
             patch("agent.pipeline.judge", lambda *a, **k: bad), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertTrue(res.insufficient)
        self.assertTrue(res.followup)
        self.assertEqual(res.recommendations, [])
        self.assertEqual(res.semantic_formulas, [])

    def test_judge_failure_is_conservative(self) -> None:
        """判定失败：不加任何语义方，但原有方剂保持不变。"""
        base = [r.formula.name for r in run(text=TEXT, kb=self.kb).recommendations]
        with patch("agent.pipeline.recall", lambda *a, **k: (ROWS, "ok:1")), \
             patch("agent.pipeline.judge", lambda *a, **k: None), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.recommendations], base)
        self.assertEqual(res.semantic_formulas, [])
        self.assertIn("判定未生效", " ".join(res.trace))

    def test_recall_unavailable_is_silent(self) -> None:
        with patch("agent.pipeline.recall", lambda *a, **k: ([], "功效段索引不存在")), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual(res.semantic_formulas, [])
        self.assertTrue(any("语义召回" in t for t in res.trace))

    def test_only_match_formulas_are_added(self) -> None:
        """判定为 unrelated/opposite 的候选不进结果。"""
        def fake_judge(text, hits, top, cands, kb, cfg=None):
            vs = [FormulaVerdict(name=c["name"], relevance="unrelated") for c in cands]
            vs[0] = FormulaVerdict(name=cands[0]["name"], relevance="match",
                                   basis="温中散寒")
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=vs)

        with patch("agent.pipeline.recall", lambda *a, **k: (ROWS, "ok:1")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.semantic_formulas], ["理中汤"])

    def test_existing_mapped_candidates_never_removed(self) -> None:
        """只增不删：即使判定把所有候选都判 unrelated，映射路径的方一首不少。"""
        base = [r.formula.name for r in run(text=TEXT, kb=self.kb).recommendations]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            vs = [FormulaVerdict(name=c["name"], relevance="unrelated") for c in cands]
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=vs)

        with patch("agent.pipeline.recall", lambda *a, **k: (ROWS, "ok:1")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.recommendations], base)

    def test_duplicate_formula_is_not_added_twice(self) -> None:
        """语义召回与映射路径撞车时，不能重复列出同一首方。"""
        base = run(text=TEXT, kb=self.kb)
        dup = base.recommendations[0].formula.name
        rows = [{"name": dup, "function": "脾胃虚寒", "source": "",
                 "composition": ["人参", "干姜", "白术"], "usage": "", "sem": 0.9}]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"),
                                 verdicts=[FormulaVerdict(name=dup, relevance="match",
                                                          basis="温中散寒")])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:1")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.semantic_formulas], [])

    def test_blocked_formula_is_not_added(self) -> None:
        """新路径不能成为绕过安全层的后门：命中 block 的方不落地。

        甘草 + 甘遂 属十八反，`check_formula` 应判 block。
        """
        rows = [{"name": "某反方", "function": "脾胃虚寒", "source": "",
                 "composition": ["甘草", "甘遂", "干姜"], "usage": "", "sem": 0.9}]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"),
                                 verdicts=[FormulaVerdict(name="某反方",
                                                          relevance="match",
                                                          basis="温中散寒")])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:1")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual(res.semantic_formulas, [])

    def test_weak_keeps_match_but_not_others(self) -> None:
        """weak 档按规格保留 match 方，只丢 opposite/unrelated。"""
        rows = ROWS + [{"name": "大黄甘草汤", "function": "胃肠积热", "source": "",
                        "composition": ["大黄", "甘草", "芒硝"], "usage": "", "sem": 0.7}]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(audit=ReasoningAudit(verdict="weak"),
                                 verdicts=[FormulaVerdict(name="理中汤", relevance="match",
                                                          basis="温中散寒"),
                                           FormulaVerdict(name="大黄甘草汤",
                                                          relevance="opposite",
                                                          basis="胃肠积热")])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:2")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.semantic_formulas], ["理中汤"])

    def test_unsupported_fusion_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            run(text=TEXT, kb=self.kb, fusion=True, fusion_mode="veto")


if __name__ == "__main__":
    unittest.main()
