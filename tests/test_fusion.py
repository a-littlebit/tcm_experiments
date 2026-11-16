"""融合仲裁的契约与校验层。全部离线可测（不调 LLM）。"""

from __future__ import annotations

import unittest

from agent.models import (DiagnosisResult, FormulaVerdict, HealthAdvice,
                          ReasoningAudit, SymptomHit)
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


class JudgeCallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.cands = [{"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛"},
                     {"name": "大黄甘草汤", "function": "胃肠积热，大便秘结"}]
        cls.top = FakeTop()

    def test_prompt_contains_evidence_and_candidates(self) -> None:
        from unittest.mock import patch

        from agent.fusion import judge
        from agent.llm import LLMConfig

        captured = {}

        def fake_chat(messages, cfg=None):
            captured["msgs"] = messages
            return '{"reasoning":{"verdict":"valid"},"formulas":[]}'

        with patch("agent.fusion.chat", fake_chat):
            judge("胃隐隐地疼，一吃凉的就加重", ["遇冷加重"], self.top,
                  self.cands, self.kb, LLMConfig(model="m", temperature=0.0))
        user = captured["msgs"][1]["content"]
        self.assertIn("遇冷加重", user)
        self.assertIn("理中汤", user)
        self.assertIn("脾胃虚寒，呕吐腹痛", user)
        self.assertIn("温中散寒", user)          # 治法必须在 prompt 里，否则 basis 无从引用

    def test_weakest_is_explicitly_optional(self) -> None:
        """干净样本不该硬凑 weakest：prompt 必须把它写成可选项。

        旧措辞是命令式「并指出 weakest」，实测干净样本 19/20 都填了值，
        且常指向 exact 原子 —— 这个字段因此没有判别力。
        """
        from agent.fusion import _JUDGE_SYSTEM

        self.assertIn("可选项", _JUDGE_SYSTEM)
        self.assertIn("留空字符串", _JUDGE_SYSTEM)
        self.assertNotIn("并指出 weakest", _JUDGE_SYSTEM)
        self.assertIn('"weakest":""', _JUDGE_SYSTEM)

    def test_p1_has_no_authority_marks(self) -> None:
        """P1：去掉勾叉与来源标签，加待审计说明（规格 §20）。

        这两类标记实测不参与判断，只给上游结论增加"已被核实"的权威感。
        """
        from unittest.mock import patch

        from agent.fusion import AUDIT_NOTICE, judge
        from agent.llm import LLMConfig

        captured = {}

        def fake_chat(messages, cfg=None):
            captured["user"] = messages[1]["content"]
            return '{"reasoning":{"verdict":"valid"},"formulas":[]}'

        with patch("agent.fusion.chat", fake_chat):
            judge("胃隐隐地疼，一吃凉的就加重", ["遇冷加重"], self.top,
                  self.cands, self.kb, LLMConfig(model="m", temperature=0.0))
        user = captured["user"]
        self.assertTrue(user.startswith(AUDIT_NOTICE))
        self.assertNotIn("✓", user)
        self.assertNotIn("✗", user)
        self.assertNotIn("（llm）", user)
        self.assertNotIn("（exact）", user)
        self.assertIn("已识别症状：遇冷加重", user)

    def test_llm_error_returns_none(self) -> None:
        from unittest.mock import patch

        from agent.fusion import judge
        from agent.llm import LLMConfig, LLMError

        def boom(messages, cfg=None):
            raise LLMError("403")

        with patch("agent.fusion.chat", boom):
            out = judge("x", [], self.top, self.cands, self.kb,
                        LLMConfig(model="m"))
        self.assertIsNone(out)

    def test_broken_json_returns_none(self) -> None:
        from unittest.mock import patch

        from agent.fusion import judge
        from agent.llm import LLMConfig

        with patch("agent.fusion.chat", lambda m, cfg=None: "不是 JSON"):
            self.assertIsNone(judge("x", [], self.top, self.cands, self.kb,
                                    LLMConfig(model="m")))

    def test_no_candidates_skips_call(self) -> None:
        from agent.fusion import judge
        from agent.llm import LLMConfig

        self.assertIsNone(judge("x", [], self.top, [], self.kb,
                                LLMConfig(model="m")))


class HintTest(unittest.TestCase):
    """提名必须由现有 atoms 重跑 diagnose 裁定，不采信 LLM 的自我陈述。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_supported_hint_gets_tier(self) -> None:
        from agent.fusion import adjudicate_hint

        hits = [_hit(a) for a in _atoms_of("S-05", self.kb, 4)]
        v = FormulaVerdict(name="理中汤", relevance="match", syndrome_hint="S-05")
        out = adjudicate_hint(v, hits, self.kb)
        self.assertIn(out.syndrome_hint_tier, ("confirmed", "suspected"))
        self.assertEqual(out.syndrome_hint, "S-05")

    def test_unsupported_hint_is_cleared(self) -> None:
        from agent.fusion import adjudicate_hint

        v = FormulaVerdict(name="理中汤", relevance="match", syndrome_hint="S-05")
        out = adjudicate_hint(v, [], self.kb)
        self.assertEqual(out.syndrome_hint, "")
        self.assertEqual(out.syndrome_hint_tier, "")

    def test_no_hint_is_returned_unchanged(self) -> None:
        from agent.fusion import adjudicate_hint

        v = FormulaVerdict(name="理中汤", relevance="match")
        self.assertEqual(adjudicate_hint(v, [], self.kb), v)


def _hit(atom_id: str) -> SymptomHit:
    from agent.store import load_knowledge as _load

    kb = _load()
    return SymptomHit(atom_id=atom_id, name=kb.atom(atom_id)["name"],
                      source="text", confidence=1.0, match="exact")


def _atoms_of(syndrome_id: str, kb, n: int = 4) -> list[str]:
    """取该证型的前 n 个主症原子，用于构造"够格"的 hits。"""
    syn = next(s for s in kb.syndromes["syndromes"] if s["id"] == syndrome_id)
    out: list[str] = []
    for item in syn["primary"]:
        for alt in item.get("alternatives") or []:
            if "atom" in alt:
                out.append(alt["atom"])
            elif "group" in alt:
                out.extend(kb.groups[alt["group"]]["atoms"])
        if len(out) >= n:
            break
    return out[:n]


class AdviseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.top = FakeTop()

    def test_profile_line_renders_demographics(self) -> None:
        from agent.fusion import profile_line
        from agent.models import PatientProfile

        line = profile_line(PatientProfile(
            age=32, sex="female", pregnant=True, conditions=["糖尿病"]))
        for token in ("32 岁", "女性", "妊娠期", "糖尿病"):
            self.assertIn(token, line)
        self.assertEqual(profile_line(None), "")

    def test_advise_puts_profile_into_prompt(self) -> None:
        """profile 必须进 prompt，否则"个性化"只是口号。"""
        from unittest.mock import patch

        from agent.fusion import advise
        from agent.llm import LLMConfig
        from agent.models import PatientProfile

        captured = {}

        def fake_chat(messages, cfg=None):
            captured["user"] = messages[1]["content"]
            return "[]"

        with patch("agent.fusion.chat", fake_chat):
            advise(self.top, [], self.kb, LLMConfig(model="m", temperature=0.0),
                   profile=PatientProfile(age=72, sex="male"))
        self.assertIn("患者情况：", captured["user"])
        self.assertIn("72 岁", captured["user"])
        self.assertIn("男性", captured["user"])

    def test_no_profile_falls_back_to_placeholder(self) -> None:
        from unittest.mock import patch

        from agent.fusion import advise
        from agent.llm import LLMConfig

        captured = {}

        def fake_chat(messages, cfg=None):
            captured["user"] = messages[1]["content"]
            return "[]"

        with patch("agent.fusion.chat", fake_chat):
            advise(self.top, [], self.kb, LLMConfig(model="m", temperature=0.0))
        self.assertIn("患者情况：未提供", captured["user"])

    def test_keeps_advice_with_valid_basis(self) -> None:
        from agent.fusion import validate_advice

        raw = [{"text": "少吃生冷，水果放常温再吃", "basis": "温中散寒"},
               {"text": "注意腹部保暖，睡觉盖好肚子", "basis": "温中散寒"},
               {"text": "三餐定时，别饿一顿饱一顿", "basis": "健脾和胃"}]
        self.assertEqual(len(validate_advice(raw, self.top, self.kb)), 3)

    def test_basis_from_treatment_flag(self) -> None:
        """basis 引治法 → True；只抄功效原文 → False（供精选排序用）。"""
        from agent.fusion import FusionOutcome, validate_judge

        raw = {"reasoning": {"verdict": "valid", "weakest": ""},
               "formulas": [
                   {"i": 1, "relevance": "match", "basis": "温中散寒"},
                   {"i": 2, "relevance": "match", "basis": "脾胃虚寒证的常用方"},
               ]}
        cands = [{"name": "理中汤", "function": "温中祛寒，补气健脾"},
                 {"name": "他方", "function": "脾胃虚寒证的常用方"}]
        out = validate_judge(raw, cands, self.top, self.kb, set())
        self.assertIsInstance(out, FusionOutcome)
        self.assertTrue(out.verdicts[0].basis_from_treatment)
        self.assertFalse(out.verdicts[1].basis_from_treatment)

    def test_strong_match_requires_function_quote(self) -> None:
        """最高档的 basis 必须是功效段原文；只写治法词应降为 match。"""
        from agent.fusion import validate_judge

        raw = {"reasoning": {"verdict": "valid", "weakest": ""},
               "formulas": [
                   {"i": 1, "relevance": "strong_match",
                    "basis": "温中散寒"},
                   {"i": 2, "relevance": "strong_match",
                    "basis": "温中祛寒，补气健脾"},
                   {"i": 3, "relevance": "strong_match",
                    "basis": "温中祛寒证……呕吐腹痛……四肢不温"},
               ]}
        cands = [{"name": "理中汤", "function": "温中祛寒，补气健脾"},
                 {"name": "他方", "function": "温中祛寒，补气健脾"},
                 {"name": "三方", "function": "温中祛寒证，呕吐腹痛，四肢不温"}]
        out = validate_judge(raw, cands, self.top, self.kb, set())
        self.assertEqual([v.relevance for v in out.verdicts],
                         ["match", "strong_match", "strong_match"])

    def test_drops_advice_with_foreign_basis(self) -> None:
        """引用别的证型的治法（清热化湿）→ 整条丢弃。"""
        from agent.fusion import validate_advice

        raw = [{"text": "多吃点绿豆汤解暑", "basis": "清热化湿"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])

    def test_drops_advice_containing_herb_names(self) -> None:
        from agent.fusion import validate_advice

        raw = [{"text": "可以泡点黄芪水喝", "basis": "温中散寒"},
               {"text": "注意腹部保暖", "basis": "温中散寒"},
               {"text": "三餐定时", "basis": "温中散寒"}]
        out = validate_advice(raw, self.top, self.kb)
        self.assertNotIn("黄芪", " ".join(a.text for a in out))

    def test_below_three_falls_back(self) -> None:
        from agent.fusion import validate_advice

        raw = [{"text": "注意腹部保暖", "basis": "温中散寒"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])

    def test_rejects_overlong_and_short(self) -> None:
        from agent.fusion import validate_advice

        raw = [{"text": "短", "basis": "温中散寒"},
               {"text": "长" * 100, "basis": "温中散寒"},
               {"text": "三餐定时", "basis": "温中散寒"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])

    def test_non_list_returns_empty(self) -> None:
        from agent.fusion import validate_advice

        self.assertEqual(validate_advice({"text": "x"}, self.top, self.kb), [])
