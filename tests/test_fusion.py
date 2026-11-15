"""融合仲裁的契约与校验层。全部离线可测（不调 LLM）。"""

from __future__ import annotations

import unittest

from agent.models import (DiagnosisResult, FormulaVerdict, HealthAdvice,
                          ReasoningAudit)
from agent.store import load_knowledge


class ContractTest(unittest.TestCase):
    def test_defaults(self) -> None:
        r = DiagnosisResult()
        self.assertEqual(r.semantic_formulas, [])
        self.assertEqual(r.verdicts, [])
        self.assertIsNone(r.audit)
        self.assertEqual(r.health_advice, [])
        self.assertEqual(r.fusion_status, "")

    def test_reasoning_audit_verdict_values(self) -> None:
        a = ReasoningAudit(verdict="invalid", weakest="遇冷加重", note="证据自相矛盾")
        self.assertEqual(a.verdict, "invalid")

    def test_formula_verdict_defaults(self) -> None:
        v = FormulaVerdict(name="理中汤", relevance="match", basis="温中散寒")
        self.assertEqual(v.syndrome_hint, "")
        self.assertEqual(v.syndrome_hint_tier, "")

    def test_health_advice_requires_basis(self) -> None:
        a = HealthAdvice(text="少喝冰饮", basis="温中散寒")
        self.assertEqual(a.basis, "温中散寒")


if __name__ == "__main__":
    unittest.main()


class FakeTop:
    """最小可用的证型桩：只需要治法与名字。

    必须指向真实证型 —— `basis` 校验要比对 KB 里的治法原文，
    桩造得太随意会让测试验的是一个不存在的治法。
    S-05 脾胃虚寒（弱）证：健脾和胃，温中散寒
    """

    syndrome_id = "S-05"
    name = "脾胃虚寒（弱）证"


class ValidateJudgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.cands = [
            {"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛，自利不渴"},
            {"name": "大黄甘草汤", "function": "胃肠积热，食已即吐，大便秘结"},
        ]
        cls.top = FakeTop()

    def _run(self, payload, hits=("遇冷加重",)):
        from agent.fusion import validate_judge
        return validate_judge(payload, self.cands, self.top, self.kb, set(hits))

    def test_accepts_well_formed(self) -> None:
        raw = {"reasoning": {"verdict": "valid", "weakest": "遇冷加重", "note": "证据一致"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "温中散寒"}]}
        out = self._run(raw)
        self.assertIsNotNone(out)
        self.assertEqual(out.audit.verdict, "valid")
        self.assertEqual(out.verdicts[0].name, "理中汤")
        self.assertEqual(out.verdicts[0].relevance, "match")

    def test_bad_verdict_drops_everything(self) -> None:
        raw = {"reasoning": {"verdict": "挺有道理"}, "formulas": []}
        self.assertIsNone(self._run(raw))

    def test_weakest_must_be_a_real_atom(self) -> None:
        raw = {"reasoning": {"verdict": "weak", "weakest": "编造的症状"}, "formulas": []}
        out = self._run(raw)
        self.assertEqual(out.audit.weakest, "")

    def test_index_out_of_range_is_dropped(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 9, "relevance": "match", "basis": "温中散寒"}]}
        self.assertEqual(self._run(raw).verdicts, [])

    def test_basis_must_be_treatment_or_function_substring(self) -> None:
        """依据既不是治法词、也不是功效段原文 → 降为 unrelated。"""
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "我觉得合适"}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "unrelated")

    def test_basis_from_function_text_is_accepted(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 2, "relevance": "opposite", "basis": "胃肠积热"}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "opposite")

    def test_hint_outside_closed_set_is_cleared(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "温中散寒",
                             "hint": "S-99"}]}
        self.assertEqual(self._run(raw).verdicts[0].syndrome_hint, "")

    def test_hint_inside_closed_set_is_kept(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "温中散寒",
                             "hint": "S-02"}]}
        self.assertEqual(self._run(raw).verdicts[0].syndrome_hint, "S-02")

    def test_unrelated_accepts_empty_basis(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 2, "relevance": "unrelated", "basis": ""}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "unrelated")

    def test_match_without_basis_is_downgraded(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": ""} ]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "unrelated")
