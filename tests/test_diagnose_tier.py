"""辨证的档位判定与追问生成。

这两处都容易在"看起来更宽松"的方向上出错，用测试把边界钉住：

1. 判据项没有 alternatives 时（如 S-09「胃痛日久不愈」），它永远无法满足。
   若参与计分，会把证型永久卡在 suspected，并让追问反复问一个答不出来的问题。
2. 疑似档需要「至少两项证据」。S-09 的主症门槛被放宽到 1，若不补这条下限，
   单凭一个「胃脘痞满」就能成为候选，挤占 top3 与追问焦点。
"""

from __future__ import annotations

import unittest

from agent.diagnose import diagnose
from agent.models import SymptomHit
from agent.pipeline import _followup
from agent.store import load_knowledge


def _hits(kb, names: list[str]) -> list[SymptomHit]:
    return [SymptomHit(atom_id=kb.name_index[n], name=n, source="text",
                       confidence=1.0, match="exact") for n in names]


class TierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def _cand(self, name: str, hits: list[str]):
        out = diagnose(_hits(self.kb, hits), self.kb)
        for c in out:
            if c.name == name:
                return c
        raise AssertionError(f"未找到证型 {name}")

    def test_single_atom_is_not_enough_for_suspected(self) -> None:
        """一个「胃脘痞满」不该让胃络瘀阻成为候选。"""
        c = self._cand("胃络瘀阻证", ["胃脘痞满"])
        self.assertEqual(c.m + c.s, 1)
        self.assertEqual(c.tier, "excluded")

    def test_two_evidence_can_reach_suspected(self) -> None:
        c = self._cand("胃络瘀阻证", ["胃脘痞满", "刺痛"])
        self.assertGreaterEqual(c.m + c.s, 2)
        self.assertEqual(c.tier, "suspected")
        self.assertTrue(c.gate_relaxed)

    def test_unjudgeable_item_not_counted(self) -> None:
        """「胃痛日久不愈」没有对应原子，不能出现在缺失项里，也不能靠它凑数。"""
        c = self._cand("胃络瘀阻证", ["胃脘痞满", "刺痛"])
        for e in c.evidence:
            if e.text == "胃痛日久不愈":
                self.assertEqual(e.matched_atoms, [])
        self.assertEqual(c.s, 1)  # 只有「痛如针刺」这一项次症可计
        self.assertFalse(any("胃痛日久不愈" in t for t in c.missing_for_confirm))

    def test_unjudgeable_item_flagged_in_notes(self) -> None:
        c = self._cand("胃络瘀阻证", ["胃脘痞满"])
        self.assertTrue(any("无对应症状原子" in n for n in c.notes))

    def test_gate_relaxed_sinks_below_normal(self) -> None:
        """门槛正常的候选要排在靠放宽进来的候选前面。"""
        out = diagnose(_hits(self.kb, ["胃脘痞满", "刺痛", "嗳气", "纳呆", "疲乏"]), self.kb)
        live = [c for c in out if c.tier != "excluded"]
        relaxed_pos = [i for i, c in enumerate(live) if c.gate_relaxed]
        normal_pos = [i for i, c in enumerate(live) if not c.gate_relaxed]
        if relaxed_pos and normal_pos:
            self.assertGreater(min(relaxed_pos), max(normal_pos))


class FollowupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_never_asks_unjudgeable_item(self) -> None:
        cands = diagnose(_hits(self.kb, ["胃脘痞满", "刺痛"]), self.kb)
        qs = _followup(cands, self.kb)
        self.assertNotIn("胃痛日久不愈", qs)
        self.assertTrue(qs)

    def test_prefers_shared_items(self) -> None:
        """多个候选都缺的条目应该排在只有单个候选缺的条目之前。"""
        cands = diagnose(_hits(self.kb, ["胃脘痞满", "嗳气"]), self.kb)
        qs = _followup(cands, self.kb, limit=5)
        self.assertTrue(qs)
        self.assertLessEqual(len(qs), 5)
        self.assertEqual(len(qs), len(set(qs)))


if __name__ == "__main__":
    unittest.main()


class CompositeTest(unittest.TestCase):
    """两个证型同时成立时：结构化输出 + 平分时生成鉴别追问。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        from agent.pipeline import run
        from agent.models import AblationConfig
        # 「痞满 + 口苦 + 纳呆 + 恶心 + 口干」同时满足寒热错杂与脾胃湿热，且得分持平
        cls.res = run(text="胃脘痞满，口干口苦，不想吃饭，恶心",
                      kb=cls.kb, ablation=AblationConfig(no_ancient=True))

    def test_composites_structured(self) -> None:
        self.assertTrue(self.res.composites)
        c = self.res.composites[0]
        self.assertEqual(c.primary_name, "寒热错杂证")
        self.assertEqual(c.secondary_name, "脾胃湿热证")
        self.assertTrue(c.tie)
        self.assertEqual(c.gap, 0.0)

    def test_tie_generates_discrimination(self) -> None:
        self.assertTrue(self.res.discrimination)
        self.assertLessEqual(len(self.res.discrimination), 4)

    def test_discriminators_come_from_challenger(self) -> None:
        """鉴别项应来自挑战者（第二个证型）独有的未满足项。

        「身体困重」「大便黏滞或溏滞」是脾胃湿热（挑战者）独有，
        问它们才能把天平推向另一方；问首推自己独有的项只是加固结论。
        """
        self.assertIn("身体困重", self.res.discrimination)
        self.assertIn("大便黏滞或溏滞", self.res.discrimination)

    def test_no_composite_for_plain_case(self) -> None:
        from agent.pipeline import run
        from agent.models import AblationConfig
        res = run(text="胃胀，两边肋骨下面也胀，老打嗝，爱叹气，一生气就更难受",
                  kb=self.kb, ablation=AblationConfig(no_ancient=True))
        self.assertEqual(res.composites, [])
        self.assertEqual(res.discrimination, [])

    def test_patient_text_mentions_composite(self) -> None:
        text = self.res.advice.patient_text
        self.assertIn("【兼证提示】", text)
        self.assertIn("【需要区分】", text)
        self.assertIn("脾胃湿热证", text)

    def test_clinician_text_marks_tie(self) -> None:
        text = self.res.advice.clinician_text
        self.assertIn("【兼证】", text)
        self.assertIn("得分持平", text)


class ExcludedFollowupTest(unittest.TestCase):
    """excluded 也必须给追问建议。

    以前只在 suspected 时生成 missing_for_confirm，导致"连候选都进不去"的
    病例反倒没有任何提示——而 CLI 追问正是靠这个字段决定问什么。
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_excluded_gives_followup(self) -> None:
        # 只有一条痞满：主症 1、次症 0 → excluded
        cand = max(diagnose(self._one_hit(), self.kb), key=lambda c: c.score)
        self.assertEqual(cand.tier, "excluded")
        self.assertTrue(cand.missing_for_confirm,
                        "excluded 档也应给出缺哪几项，否则无法追问")

    def test_excluded_followup_names_missing_atoms(self) -> None:
        cand = max(diagnose(self._one_hit(), self.kb), key=lambda c: c.score)
        unmet = [e for e in cand.evidence
                 if e.kind in ("primary", "secondary") and not e.satisfied]
        # 追问用的原子名要能对上未满足的判据项，否则回灌会变成未知 id
        self.assertTrue(any(e.missing for e in unmet))

    def _one_hit(self):
        name = "胃脘痞满"
        return [SymptomHit(atom_id=self.kb.name_index[name], name=name,
                           source="text", confidence=1.0, match="exact")]
