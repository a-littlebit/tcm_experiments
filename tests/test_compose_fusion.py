"""融合结果的呈现契约。

两条不可退让的：
- 患者端永远不出现方名（含语义方）—— 方名是可执行信息
- 免责声明永远在
"""

from __future__ import annotations

import unittest

from agent.compose import compose
from agent.models import (ConfirmHint, DiagnosisResult, FormulaCandidate,
                          FormulaRecommendation, HealthAdvice, SafetyReport,
                          SyndromeCandidate)
from agent.store import load_knowledge

KB = load_knowledge()


def _result() -> DiagnosisResult:
    r = DiagnosisResult()
    r.candidates = [SyndromeCandidate(syndrome_id="S-05", name="脾胃虚寒（弱）证",
                                      tier="confirmed", score=0.6, m=2, s=2,
                                      t_ratio=0.0)]
    f = FormulaCandidate(name="理中汤", source_kind="guideline")
    r.recommendations = [FormulaRecommendation(formula=f,
                                               safety=SafetyReport(action="ok"))]
    return r


class PatientAdviceTest(unittest.TestCase):
    def test_uses_health_advice_when_present(self) -> None:
        r = _result()
        r.health_advice = [HealthAdvice(text="少吃生冷，水果放常温", basis="温中散寒"),
                           HealthAdvice(text="注意腹部保暖", basis="温中散寒"),
                           HealthAdvice(text="三餐定时", basis="健脾和胃")]
        text = compose(r, KB).patient_text
        self.assertIn("少吃生冷", text)
        self.assertNotIn("慎起居", text)

    def test_falls_back_to_template(self) -> None:
        text = compose(_result(), KB).patient_text
        self.assertIn("慎起居", text)

    def test_patient_never_sees_formula_names(self) -> None:
        """既有安全不变量：患者端不出现方名（含语义方）。"""
        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="干姜粥", source_kind="ancient"),
            safety=SafetyReport(action="ok"), is_backup=True)]
        text = compose(r, KB).patient_text
        self.assertNotIn("干姜粥", text)
        self.assertIn("典籍", text)

    def test_disclaimer_always_present(self) -> None:
        self.assertIn("不能替代", compose(_result(), KB).patient_text)


class ClinicianSemanticTest(unittest.TestCase):
    def _with_semantic(self) -> DiagnosisResult:
        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="干姜粥", source_kind="ancient",
                                     local_source="《寿亲养老新书》",
                                     rank_reason=["语义召回 0.81", "依据 温中散寒"]),
            safety=SafetyReport(action="ok"), is_backup=True)]
        return r

    def test_lists_semantic_formulas_with_basis(self) -> None:
        text = compose(self._with_semantic(), KB).clinician_text
        self.assertIn("干姜粥", text)
        self.assertIn("温中散寒", text)
        self.assertIn("语义佐证", text)

    def test_lists_opposite_verdicts(self) -> None:
        from agent.models import FormulaVerdict

        r = self._with_semantic()
        r.verdicts = [FormulaVerdict(name="大黄甘草汤", relevance="opposite",
                                     basis="胃肠积热")]
        text = compose(r, KB).clinician_text
        self.assertIn("方向相反", text)
        self.assertIn("大黄甘草汤", text)

    def test_lists_hinted_syndrome_only_with_tier(self) -> None:
        from agent.models import FormulaVerdict

        r = self._with_semantic()
        r.verdicts = [FormulaVerdict(name="柴胡疏肝散", relevance="match",
                                     basis="疏肝", syndrome_hint="S-99",
                                     syndrome_hint_tier="suspected")]
        text = compose(r, KB).clinician_text
        self.assertIn("另一可能方向", text)
        # S-99 不在 KB 里，退回显示编号本身，而不是崩
        self.assertIn("S-99", text)

    def test_no_semantic_block_when_empty(self) -> None:
        text = compose(_result(), KB).clinician_text
        self.assertNotIn("语义佐证", text)


if __name__ == "__main__":
    unittest.main()


class ConfirmHintRenderTest(unittest.TestCase):
    def _with_hint(self) -> DiagnosisResult:
        r = _result()
        r.confirm_hints = [ConfirmHint(
            atom="胃脘隐痛", question="请再确认一下：你说的「胃里隐隐地疼」是确实存在的吗？",
            confidence=0.85, match="llm")]
        return r

    def test_patient_sees_confirmation_block(self) -> None:
        text = compose(self._with_hint(), KB).patient_text
        self.assertIn("【建议确认】", text)
        self.assertIn("请再确认一下", text)
        self.assertIn("结论可能需要调整", text)

    def test_patient_still_sees_no_formula_names(self) -> None:
        r = self._with_hint()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="干姜粥", source_kind="ancient"),
            safety=SafetyReport(action="ok"), is_backup=True)]
        self.assertNotIn("干姜粥", compose(r, KB).patient_text)

    def test_clinician_sees_confidence_annotation(self) -> None:
        text = compose(self._with_hint(), KB).clinician_text
        self.assertIn("【待确认证据", text)
        self.assertIn("0.85", text)
        self.assertIn("llm", text)
        self.assertIn("不是临床确凿度", text)

    def test_no_block_when_no_hint(self) -> None:
        doc = compose(_result(), KB)
        self.assertNotIn("【建议确认】", doc.patient_text)
        self.assertNotIn("【待确认证据", doc.clinician_text)


class SemanticGradeRenderTest(unittest.TestCase):
    """医生端要能区分「高度吻合」与「方向一致」。"""

    def test_strong_match_shows_grade(self) -> None:
        from agent.models import FormulaVerdict

        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="理中汤", source_kind="ancient",
                                     rank_reason=["语义召回 0.82", "依据 温中散寒"]),
            safety=SafetyReport(action="ok"), is_backup=True)]
        r.verdicts = [FormulaVerdict(name="理中汤", relevance="strong_match",
                                     basis="温中散寒")]
        text = compose(r, KB).clinician_text
        self.assertIn("高度吻合", text)

    def test_plain_match_shows_direction_only(self) -> None:
        from agent.models import FormulaVerdict

        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="理中汤", source_kind="ancient"),
            safety=SafetyReport(action="ok"), is_backup=True)]
        r.verdicts = [FormulaVerdict(name="理中汤", relevance="match",
                                     basis="温中散寒")]
        lines = compose(r, KB).clinician_text.splitlines()
        line = next(l for l in lines if l.strip().startswith("· 理中汤"))
        self.assertIn("方向一致", line)
        self.assertNotIn("高度吻合", line)


class AdviceSafetyNoteTest(unittest.TestCase):
    """医生端要让医师看到建议，并明确它没做人群安全校验。"""

    def _with_advice(self) -> DiagnosisResult:
        r = _result()
        r.health_advice = [HealthAdvice(text="少吃生冷，水果放常温", basis="温中散寒")]
        return r

    def test_clinician_sees_advice_and_boundary(self) -> None:
        text = compose(self._with_advice(), KB).clinician_text
        self.assertIn("【生活调理（患者端同步）】", text)
        self.assertIn("少吃生冷", text)
        self.assertIn("未按妊娠、哺乳、基础病等人群因素做安全校验", text)
        self.assertIn("请医师自行把关", text)

    def test_no_block_without_advice(self) -> None:
        text = compose(_result(), KB).clinician_text
        self.assertNotIn("【生活调理（患者端同步）】", text)
        self.assertNotIn("人群因素做安全校验", text)

    def test_patient_side_has_no_checklist_language(self) -> None:
        """这段是给医师看的，患者端不该出现"安全校验"这类内部措辞。"""
        text = compose(self._with_advice(), KB).patient_text
        self.assertNotIn("安全校验", text)
