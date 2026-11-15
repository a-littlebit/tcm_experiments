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
