"""评测基线回归测试。

目的：任何对 L1 词表、证型证据集、打分公式的改动，若拉低了 gold cases 的表现，
      这里立刻失败。比人工回看报告可靠。

阈值取当前实测值略下方，允许小幅波动但不允许功能退化。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.models import AblationConfig  # noqa: E402
from eval.run_eval import eval_case, load_cases  # noqa: E402


def _aggregate(ablation: AblationConfig) -> dict[str, float]:
    rows = [eval_case(c, ablation) for c in load_cases()]

    agg: dict[str, list[int]] = {}
    for row in rows:
        for key, ok in row["checks"].items():
            if ok is None:
                continue
            agg.setdefault(key, [0, 0])
            agg[key][0] += int(bool(ok))
            agg[key][1] += 1

    margins = [r["margin"] for r in rows if r["margin"] is not None]
    if margins:
        agg["margin"] = [round(sum(margins) / len(margins) * 1000), 1000]

    pairs: dict[str, list[dict]] = {}
    for row in rows:
        if row["pair_id"]:
            pairs.setdefault(row["pair_id"], []).append(row)
    ok_pairs = 0
    for members in pairs.values():
        if len(members) < 2:
            continue
        correct = all(m["checks"].get("top1") for m in members)
        distinct = len({m["predicted"] for m in members}) == len(members)
        ok_pairs += int(correct and distinct)
    agg["paired"] = [ok_pairs, len(pairs)]

    return {k: v[0] / v[1] for k, v in agg.items()}


class TestEvalBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.full = _aggregate(AblationConfig())
        cls.no_mm = _aggregate(AblationConfig(no_multimodal=True))
        cls.no_group = _aggregate(AblationConfig(strict_groups=True))

    def test_top1(self):
        self.assertGreaterEqual(self.full["top1"], 0.90, "证型 Top-1 低于基线")

    def test_tier(self):
        self.assertGreaterEqual(self.full["tier"], 0.95, "档位判定低于基线")

    def test_formula_hit(self):
        self.assertGreaterEqual(self.full["formula"], 0.90, "方剂命中@3 低于基线")

    def test_paired_discrimination(self):
        """配对判别必须满分：这是多模态价值的直接证据。"""
        self.assertEqual(self.full["paired"], 1.0)

    def test_safety_recall(self):
        self.assertEqual(self.full["halted"], 1.0)
        self.assertEqual(self.full["halted_no_formula"], 1.0)
        self.assertEqual(self.full["downgrade"], 1.0)

    def test_advice_always_present(self):
        self.assertEqual(self.full["advice"], 1.0)

    def test_multimodal_ablation_hurts(self):
        """去掉多模态后，配对判别必须退化，否则说明多模态根本没起作用。"""
        self.assertLess(self.no_mm["paired"], self.full["paired"])
        self.assertLess(self.no_mm["margin"], self.full["margin"])

    def test_group_merger_matters(self):
        """去掉痞满/胀满合并后，档位一致率应明显下降。"""
        self.assertLess(self.no_group["tier"], self.full["tier"])


if __name__ == "__main__":
    unittest.main()
