"""文本归一（口语 → 症状原子）的行为锁定。

这些用例锁定的是**机制**，不是某句话的特例：
- 虚词剥离后应命中
- 模糊匹配的端字护栏必须生效（否则 `嘴里发` 会对上 `嘴里发干`）
- 否定词不越过动词体标记
- 分句边界不被跨越
- 证据分级：模糊命中不算「确证」
- 证据不足时不出方
"""

from __future__ import annotations

import unittest

from agent.models import AblationConfig
from agent.normalize import CONF_FUZZY, from_text, normalize
from agent.pipeline import run
from agent.store import load_knowledge


def atoms(text: str, kb=None) -> set[str]:
    kb = kb or load_knowledge()
    return {h.atom_id for h in from_text(text, kb)}


class TestFillerStripping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_inserted_function_word_still_hits(self):
        """「两边肋骨下面也发胀」比词表多一个「也」和一个「发」。"""
        self.assertIn("L1-S007", atoms("两边肋骨下面也发胀，一生气就更明显", self.kb))

    def test_removed_particle_still_hits(self):
        """词表是「吃完就胀」，患者说「吃完胀」。"""
        self.assertIn("L1-S029", atoms("吃完饭胀得难受", self.kb))

    def test_longer_variant_wins_over_shorter(self):
        """「饿了吧又不想吃」要命中饥不欲食，不能被「不想吃」独占。"""
        got = atoms("饿了吧又不想吃，嘴里发干", self.kb)
        self.assertIn("L1-S030", got)


class TestFuzzyGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_truncated_window_must_not_match(self):
        """`嘴里发` 是残窗，不能对上 `嘴里发干` / `嘴里发黏`。

        这是端字护栏存在的全部理由：差异字（苦/干/黏）恰好是判别字。
        """
        got = atoms("嘴里发苦，早上起来尤其明显", self.kb)
        self.assertIn("L1-S017", got)
        self.assertNotIn("L1-S016", got)   # 口干
        self.assertNotIn("L1-S062", got)   # 口黏

    def test_fuzzy_hit_is_not_confirmed(self):
        """模糊命中只给 0.75，不计入确证原子。"""
        hits = [h for h in from_text("两边肋骨下面也发胀", self.kb) if h.atom_id == "L1-S007"]
        self.assertTrue(hits)
        self.assertEqual(hits[0].confidence, CONF_FUZZY)
        self.assertFalse(hits[0].is_confirmed)


class TestNegation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_negated_symptom_dropped(self):
        got = atoms("我没有反酸，也不烧心，就是胃有点胀", self.kb)
        self.assertNotIn("L1-S025", got)
        self.assertNotIn("L1-S032", got)
        self.assertIn("L1-S002", got)

    def test_negation_does_not_cross_aspect_marker(self):
        """「睡不着心里烦」的「不」属于「睡不着」，不该否定「心里烦」。"""
        got = atoms("晚上睡不着心里烦", self.kb)
        self.assertIn("L1-S045", got)   # 失眠
        self.assertIn("L1-S019", got)   # 心烦

    def test_negation_does_not_cross_clause(self):
        got = atoms("没有口苦，嘴里就是干", self.kb)
        self.assertNotIn("L1-S017", got)
        self.assertIn("L1-S016", got)


class TestPatterns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_warm_and_press_pattern(self):
        """「捂着热乎乎的就舒服」中间隔了 6 个字，旧模式 {0,4} 会漏。"""
        self.assertIn("L1-S005", atoms("胃里老是隐隐地不舒服，捂着热乎乎的就舒服点儿", self.kb))

    def test_pattern_not_blocked_by_term_hit(self):
        """「天不亮就拉肚子」里「拉肚子」已被词面命中，模式仍要能补出黎明泄泻。"""
        got = atoms("天不亮就得起来拉肚子", self.kb)
        self.assertIn("L1-S048", got)


class TestSpansAndClauses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_span_stays_inside_clause(self):
        text = "胃里堵得慌，大便干"
        for h in from_text(text, self.kb):
            a, b = h.span
            seg = text[a:b]
            self.assertNotIn("，", seg, f"{h.name} 的 span 跨了分句：{seg!r}")


class TestEvidenceGate(unittest.TestCase):
    """证据不足时不出方，改追问。"""

    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge()

    def test_thin_evidence_refuses_formula(self):
        # 2 主症 + 0 次症 = suspected，且允许出方要求「s≥1 或 m≥3」
        res = run(text="胃胀，吃完饭胀得更明显，特别容易饿", kb=self.kb,
                  ablation=AblationConfig(no_ancient=True))
        self.assertTrue(res.insufficient)
        self.assertFalse(res.recommendations)
        self.assertTrue(res.followup)

    def test_gate_can_be_ablated(self):
        res = run(text="胃胀，吃完饭胀得更明显，特别容易饿", kb=self.kb,
                  ablation=AblationConfig(no_ancient=True, no_insufficient_gate=True))
        self.assertFalse(res.insufficient)


if __name__ == "__main__":
    unittest.main()
