"""融合步骤的编排契约：开关、降级、只增不删。全部用桩替掉 LLM 与检索。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from agent.fusion import FusionOutcome
from agent.models import (ConfirmHint, FormulaVerdict, HealthAdvice,
                          ReasoningAudit)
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

    def test_match_results_are_capped_by_semantic_score(self) -> None:
        """判定把 6 首都判 match 时，只取语义分最高的 3 首。

        实测首跑有 20 首被判 match 并全部落地，医生端被佐证刷屏；
        靠 prompt 的"宁缺勿滥"挡不住，必须由编排层兜底。
        """
        from agent.pipeline import MAX_SEMANTIC_ADD

        rows = [{"name": f"方{i}", "function": "脾胃虚寒", "source": "",
                 "composition": ["人参", "干姜", "白术"], "usage": "",
                 "sem": 0.9 - i * 0.05} for i in range(6)]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(
                audit=ReasoningAudit(verdict="valid"),
                verdicts=[FormulaVerdict(name=c["name"], relevance="match",
                                         basis="温中散寒") for c in cands])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:6")),              patch("agent.pipeline.judge", fake_judge),              patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual(len(res.semantic_formulas), MAX_SEMANTIC_ADD)
        self.assertEqual([r.formula.name for r in res.semantic_formulas],
                         ["方0", "方1", "方2"])

    def test_judge_receives_at_most_fifteen_candidates(self) -> None:
        from agent.pipeline import FUSION_JUDGE_N

        rows = [{"name": f"方{i}", "function": "脾胃虚寒", "source": "",
                 "composition": ["人参", "干姜", "白术"], "usage": "",
                 "sem": 0.9 - i * 0.01} for i in range(30)]
        seen = {}

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            seen["n"] = len(cands)
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=[])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:30")),              patch("agent.pipeline.judge", fake_judge),              patch("agent.pipeline.advise", lambda *a, **k: []):
            run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual(seen["n"], FUSION_JUDGE_N)

    def test_unsupported_fusion_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            run(text=TEXT, kb=self.kb, fusion=True, fusion_mode="veto")


if __name__ == "__main__":
    unittest.main()


class CapAfterSafetyTest(unittest.TestCase):
    """被安全校验拦掉的方不能占用落地名额。"""

    def test_blocked_rows_do_not_consume_slots(self) -> None:
        from agent.pipeline import MAX_SEMANTIC_ADD

        kb = load_knowledge()
        # 前 2 首含十八反组合会被 block，后 3 首正常
        rows = []
        for i in range(2):
            rows.append({"name": f"反方{i}", "function": "脾胃虚寒", "source": "",
                         "composition": ["甘草", "甘遂", "干姜"], "usage": "",
                         "sem": 0.95 - i * 0.01})
        for i in range(MAX_SEMANTIC_ADD):
            rows.append({"name": f"良方{i}", "function": "脾胃虚寒", "source": "",
                         "composition": ["人参", "干姜", "白术"], "usage": "",
                         "sem": 0.90 - i * 0.01})

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(
                audit=ReasoningAudit(verdict="valid"),
                verdicts=[FormulaVerdict(name=c["name"], relevance="match",
                                         basis="温中散寒") for c in cands])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:N")), \
             patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            res = run(text=TEXT, kb=kb, fusion=True)
        names = [r.formula.name for r in res.semantic_formulas]
        self.assertEqual(len(names), MAX_SEMANTIC_ADD)
        self.assertEqual(names, [f"良方{i}" for i in range(MAX_SEMANTIC_ADD)])


class ConfirmHintTest(unittest.TestCase):
    """weakest 追问是软提示：只新增确认问题，不拦截出方。"""

    @classmethod
    def setUpClass(cls) -> None:
        from agent.normalize import normalize

        cls.kb = load_knowledge()
        cls.hits = normalize(text=TEXT, kb=cls.kb)
        cls.first = cls.hits[0].name

    def _run(self, audit):
        base = run(text=TEXT, kb=self.kb)
        rows = [{"name": "理中汤", "function": "温中祛寒", "source": "",
                 "composition": ["人参", "干姜", "白术"], "usage": "", "sem": 0.9}]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(audit=audit, verdicts=[])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:1")),              patch("agent.pipeline.judge", fake_judge),              patch("agent.pipeline.advise", lambda *a, **k: []):
            got = run(text=TEXT, kb=self.kb, fusion=True)
        return base, got

    def test_nonempty_weakest_generates_one_hint(self) -> None:
        base, got = self._run(ReasoningAudit(verdict="valid", weakest=self.first))
        self.assertEqual(len(got.confirm_hints), 1)
        hint = got.confirm_hints[0]
        self.assertIsInstance(hint, ConfirmHint)
        self.assertEqual(hint.atom, self.first)
        self.assertIn("请再确认一下", hint.question)
        self.assertIn(hint.question, got.followup)

    def test_does_not_block_or_change_formulas(self) -> None:
        base, got = self._run(ReasoningAudit(verdict="valid", weakest=self.first))
        self.assertFalse(got.insufficient)
        self.assertEqual(
            [(r.formula.name, r.safety.action) for r in got.recommendations],
            [(r.formula.name, r.safety.action) for r in base.recommendations],
        )
        self.assertEqual(got.semantic_formulas, [])

    def test_empty_weakest_generates_nothing(self) -> None:
        _, got = self._run(ReasoningAudit(verdict="valid", weakest=""))
        self.assertEqual(got.confirm_hints, [])
        self.assertEqual(got.followup, [])

    def test_unknown_weakest_is_ignored(self) -> None:
        _, got = self._run(ReasoningAudit(verdict="weak", weakest="编造的症状"))
        self.assertEqual(got.confirm_hints, [])

    def test_invalid_verdict_puts_confirmation_first(self) -> None:
        """证据冲突时，针对性确认必须排在通用追问之前，且不重复出现。"""
        _, got = self._run(ReasoningAudit(verdict="invalid", weakest=self.first))
        self.assertTrue(got.insufficient)
        self.assertEqual(len(got.confirm_hints), 1)
        self.assertEqual(got.followup[0], got.confirm_hints[0].question)
        self.assertEqual(got.followup.count(got.confirm_hints[0].question), 1)


class AdviceDecoupledTest(unittest.TestCase):
    """健康建议与 fusion 解耦：只依赖 top，由 llm_advice 独立控制。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.fake = [HealthAdvice(text="少吃生冷，水果放常温", basis="温中散寒")]

    def test_runs_without_fusion(self) -> None:
        with patch("agent.pipeline.advise", lambda *a, **k: self.fake):
            res = run(text=TEXT, kb=self.kb, llm_advice=True)
        self.assertEqual(len(res.health_advice), 1)
        self.assertEqual(res.fusion_status, "")

    def test_fusion_no_longer_implies_advice(self) -> None:
        rows = [{"name": "理中汤", "function": "温中祛寒", "source": "",
                 "composition": ["人参", "干姜", "白术"], "usage": "", "sem": 0.9}]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=[])

        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:1")),              patch("agent.pipeline.judge", fake_judge),              patch("agent.pipeline.advise", lambda *a, **k: self.fake):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual(res.health_advice, [])

    def test_still_runs_when_insufficient(self) -> None:
        """证据不足转追问时 top 仍在，建议不该跟着消失（补 §16.5 缺口）。"""
        with patch("agent.pipeline.advise", lambda *a, **k: self.fake):
            res = run(text="胃里胀，吃不下", kb=self.kb,
                      min_confirmed_atoms=99, llm_advice=True)
        self.assertTrue(res.insufficient)
        self.assertIsNotNone(res.top)
        self.assertEqual(len(res.health_advice), 1)

    def test_off_by_default(self) -> None:
        with patch("agent.pipeline.advise", lambda *a, **k: self.fake):
            res = run(text=TEXT, kb=self.kb)
        self.assertEqual(res.health_advice, [])


class SemanticRankTest(unittest.TestCase):
    """精选排序：match 程度 > basis 质量 > sem。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def _run(self, rows, verdicts):
        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:%d" % len(rows))),              patch("agent.pipeline.judge",
                   lambda *a, **k: FusionOutcome(
                       audit=ReasoningAudit(verdict="valid"), verdicts=verdicts)),              patch("agent.pipeline.advise", lambda *a, **k: []):
            return run(text=TEXT, kb=self.kb, fusion=True)

    def test_strong_beats_match_even_with_lower_sem(self) -> None:
        rows = [
            {"name": "弱吻合方", "function": "温中祛寒", "source": "",
             "composition": ["人参", "干姜"], "usage": "", "sem": 0.50},
            {"name": "强吻合方", "function": "温中散寒，治胃脘冷痛喜温", "source": "",
             "composition": ["白术", "茯苓"], "usage": "", "sem": 0.99},
        ]
        verdicts = [
            FormulaVerdict(name="弱吻合方", relevance="match",
                           basis="温中", basis_from_treatment=True),
            FormulaVerdict(name="强吻合方", relevance="strong_match",
                           basis="温中散寒，治胃脘冷痛喜温", basis_from_treatment=False),
        ]
        res = self._run(rows, verdicts)
        self.assertEqual([f.formula.name for f in res.semantic_formulas][:2],
                         ["强吻合方", "弱吻合方"])

    def test_function_basis_beats_treatment_basis_same_degree(self) -> None:
        """同为 match 时，引功效段原文（具体对应）优先于只引治法词。"""
        rows = [
            {"name": "引治法方", "function": "温中祛寒", "source": "",
             "composition": ["人参", "干姜"], "usage": "", "sem": 0.99},
            {"name": "引原文方", "function": "温中祛寒，补气健脾", "source": "",
             "composition": ["白术", "茯苓"], "usage": "", "sem": 0.50},
        ]
        verdicts = [
            FormulaVerdict(name="引治法方", relevance="match",
                           basis="温中散寒", basis_from_treatment=True),
            FormulaVerdict(name="引原文方", relevance="match",
                           basis="温中祛寒，补气健脾", basis_from_treatment=False),
        ]
        res = self._run(rows, verdicts)
        self.assertEqual([f.formula.name for f in res.semantic_formulas][:2],
                         ["引原文方", "引治法方"])

    def test_no_fill_to_limit(self) -> None:
        """正向候选只有 1 首时只输出 1 首，不为凑满 3 首拉低标准。"""
        rows = [{"name": "独苗方", "function": "温中散寒，治胃脘冷痛", "source": "",
                 "composition": ["人参", "干姜"], "usage": "", "sem": 0.60}]
        verdicts = [FormulaVerdict(name="独苗方", relevance="strong_match",
                                   basis="温中散寒，治胃脘冷痛",
                                   basis_from_treatment=False)]
        res = self._run(rows, verdicts)
        self.assertEqual(len(res.semantic_formulas), 1)
