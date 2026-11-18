# -*- coding: utf-8 -*-
"""脉象仪报告 → 内部原子的映射。

设备报的是「弦 / 沉细 / 平 / 平细」这类脉名，系统内部是 L1 原子；
映射错了会让证型判据吃错证据，比崩溃更难发现。
"""

from __future__ import annotations

import unittest

from agent.pulse_map import map_label, map_labels


class SingleLabelTest(unittest.TestCase):
    def test_single_char(self) -> None:
        self.assertEqual(map_label("弦"), (["L1-P001"], False))

    def test_with_pulse_prefix(self) -> None:
        self.assertEqual(map_label("脉细"), (["L1-P002"], False))

    def test_compound_splits(self) -> None:
        atoms, normal = map_label("沉细")
        self.assertEqual(atoms, ["L1-P005", "L1-P002"])
        self.assertFalse(normal)

    def test_normal_is_not_an_atom(self) -> None:
        """「平」是正常脉，不该产生任何原子。"""
        self.assertEqual(map_label("平"), ([], True))

    def test_near_normal_keeps_deviation(self) -> None:
        """「平细」表示接近正常但偏细，仍应保留"细"。"""
        self.assertEqual(map_label("平细"), (["L1-P002"], False))

    def test_unknown_label_is_empty(self) -> None:
        self.assertEqual(map_label("芤"), ([], False))


class BatchTest(unittest.TestCase):
    def test_mixed_report(self) -> None:
        r = map_labels("弦,沉细,平")
        self.assertEqual(r.atoms, ["L1-P001", "L1-P005", "L1-P002"])
        self.assertTrue(r.normal)

    def test_chinese_separators(self) -> None:
        r = map_labels("弦、滑，数")
        self.assertEqual(r.atoms, ["L1-P001", "L1-P003", "L1-P006"])

    def test_duplicates_removed(self) -> None:
        r = map_labels("细,平细")
        self.assertEqual(r.atoms, ["L1-P002"])

    def test_unmapped_collected_not_raised(self) -> None:
        r = map_labels("芤,弦")
        self.assertEqual(r.atoms, ["L1-P001"])
        self.assertEqual(r.unmapped, ["芤"])

    def test_audit_is_serializable(self) -> None:
        import json

        json.dumps(map_labels("弦,平").as_dict(), ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
