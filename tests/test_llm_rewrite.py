"""LLM 改写的守卫测试。

全部用假客户端，不发真实请求、不消耗 token。
核心要验证的是：**模型说错话时必须退回模板，而且不能让错误内容漏到输出里。**
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.compose import compose, clinician_body, patient_intro  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.llm import LLMConfig  # noqa: E402
from agent.models import DiagnosisResult  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.rewrite import make_rewriter, validate  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

KB = load_knowledge()
SYMPTOMS = "最近吃不下饭，肚子胀，大便不成形，没力气"


def build() -> DiagnosisResult:
    hits = normalize(text=SYMPTOMS, kb=KB)
    res = DiagnosisResult(hits=hits, candidates=diagnose(hits, KB))
    # 补上推荐方，doctor 端才有方名可校验
    from agent.models import FormulaCandidate, FormulaRecommendation, SafetyReport
    f = FormulaCandidate(
        name="香砂六君子汤", source_kind="guideline", evidence_level="Ⅲ级",
        strength="强推荐",
        composition=["党参", "白术", "茯苓", "甘草", "陈皮", "半夏", "砂仁", "木香"],
        dosage="每日1剂，水煎2次，取汁300-400ml，分早晚2次饭前服。",
        course="4周", syndrome_id="FD-02", syndrome_name="脾虚气滞证",
    )
    res.recommendations.append(
        FormulaRecommendation(formula=f, safety=SafetyReport(action="ok"))
    )
    return res


def faithful(messages, cfg) -> str:
    """忠实改写：只加前缀，不改内容 → 应该通过全部校验。"""
    body = messages[1]["content"].split("待改写文本：\n", 1)[1]
    return "（改写）" + body


def over_short(messages, cfg) -> str:
    return "没事。"


def leak_dosage(messages, cfg) -> str:
    return "你可以服用香砂六君子汤，每日1剂，水煎2次，取汁300ml，疗程4周。"


def hallucinate_herb(messages, cfg) -> str:
    return "建议用香砂六君子汤，加鹿茸、冬虫夏草、人参同煎，效果更好。"


def drop_formula(messages, cfg) -> str:
    body = messages[1]["content"].split("待改写文本：\n", 1)[1]
    return body.replace("香砂六君子汤", "某方")


class TestValidate(unittest.TestCase):
    def test_clean_passes(self):
        orig = patient_intro(build())
        self.assertEqual(validate(orig, "（改写）" + orig, "patient", KB), [])

    def test_dosage_on_patient_rejected(self):
        orig = patient_intro(build())
        problems = validate(orig, leak_dosage(None, None), "patient", KB)
        self.assertTrue(problems)
        self.assertTrue(any("剂量" in p or "临床表述" in p for p in problems))

    def test_hallucinated_herb_rejected(self):
        orig = patient_intro(build())
        problems = validate(orig, hallucinate_herb(None, None), "patient", KB)
        self.assertTrue(any("药名" in p for p in problems), problems)

    def test_short_output_rejected(self):
        orig = patient_intro(build())
        self.assertTrue(any("过短" in p for p in validate(orig, over_short(None, None), "patient", KB)))

    def test_dropped_formula_rejected(self):
        orig = clinician_body(build(), KB)
        out = orig.replace("香砂六君子汤", "某方")
        problems = validate(orig, out, "clinician", KB)
        self.assertTrue(any("丢失了方剂" in p for p in problems), problems)

    def test_herb_in_original_allowed(self):
        """原文里有的药名，改写中出现不算幻觉。"""
        orig = clinician_body(build(), KB)
        self.assertEqual(validate(orig, orig, "clinician", KB), [])


class TestComposeWithLLM(unittest.TestCase):
    def test_faithful_rewrite_adopted(self):
        res = build()
        doc = compose(res, KB, rewriter=make_rewriter(KB, LLMConfig(), chat_fn=faithful))
        self.assertEqual(doc.degraded, [])
        self.assertTrue(doc.patient_text.startswith("（改写）"))

    def test_fixed_sections_never_touched(self):
        """生活建议、免责、出处必须来自模板，模型改不到。"""
        res = build()
        doc = compose(res, KB, rewriter=make_rewriter(KB, LLMConfig(), chat_fn=faithful))
        self.assertIn("【生活调理】", doc.patient_text)
        self.assertIn("不构成医学诊断", doc.patient_text)
        self.assertIn("【判据来源】", doc.clinician_text)
        self.assertIn("最终处方由医师判断", doc.clinician_text)

    def test_patient_leak_falls_back_only_patient(self):
        """患者端被拒时，医生端仍可正常改写——两端分别降级。"""
        res = build()
        doc = compose(res, KB, rewriter=make_rewriter(KB, LLMConfig(), chat_fn=leak_dosage))
        self.assertTrue(any("患者端" in d for d in doc.degraded))
        # 患者端退回模板：不应出现剂量
        self.assertNotIn("每日1剂", doc.patient_text)
        self.assertIn("【生活调理】", doc.patient_text)

    def test_missing_key_degrades_gracefully(self):
        """没有 API key 时不应抛错，直接走模板。"""
        from agent.llm import chat as real_chat

        res = build()
        cfg = LLMConfig(api_key_env="DEFINITELY_NOT_SET_ENV")
        doc = compose(res, KB, rewriter=make_rewriter(KB, cfg, chat_fn=real_chat))
        self.assertEqual(len(doc.degraded), 1)  # 默认只改患者端
        self.assertIn("未设置环境变量", doc.degraded[0])
        self.assertTrue(doc.patient_text.strip())

    def test_clinician_only_when_targeted(self):
        """默认不改医生端——结构化内容改写收益低且 token 成本高。"""
        from agent.llm import chat as real_chat

        res = build()
        cfg = LLMConfig(api_key_env="DEFINITELY_NOT_SET_ENV")
        # 只改患者端：医生端不应出现降级记录
        doc = compose(res, KB, rewriter=make_rewriter(KB, cfg, chat_fn=real_chat),
                      rewrite_targets=("patient",))
        self.assertEqual(len(doc.degraded), 1)

        # 显式要求两端：应各降级一次
        doc2 = compose(res, KB, rewriter=make_rewriter(KB, cfg, chat_fn=real_chat),
                       rewrite_targets=("patient", "clinician"))
        self.assertEqual(len(doc2.degraded), 2)

    def test_template_mode_unchanged(self):
        """不传 rewriter 时行为与之前完全一致。"""
        res = build()
        doc = compose(res, KB)
        self.assertEqual(doc.degraded, [])
        self.assertTrue(doc.patient_text.startswith("【初步判断】"))


class TestCache(unittest.TestCase):
    def test_same_messages_hit_cache(self):
        """相同请求应命中缓存，不重复计费。"""
        from agent.llm import _cache_key

        msgs = [{"role": "user", "content": "同一问题"}]
        cfg = LLMConfig()
        self.assertEqual(_cache_key(cfg, msgs), _cache_key(cfg, list(msgs)))


if __name__ == "__main__":
    unittest.main()
