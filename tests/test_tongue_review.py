# -*- coding: utf-8 -*-
"""舌象证据层：医生修正的解析、叠加与回灌。

这些行为错了会很难发现——医生以为改了、系统其实没改，或者原始模型输出
被覆盖导致"模型哪里弱"再也查不出来。
"""

from __future__ import annotations

import unittest

from agent.tongue_review import (ABSENT, NOT_ASSESSED, PRESENT, apply,
                                 merge_modality, parse_fixes)


class ParseTest(unittest.TestCase):
    def test_parse_basic(self) -> None:
        got = parse_fixes("L1-T018:absent, L1-T007:present")
        self.assertEqual(got, {"L1-T018": ABSENT, "L1-T007": PRESENT})

    def test_parse_rejects_bad_state(self) -> None:
        with self.assertRaises(ValueError):
            parse_fixes("L1-T018:maybe")

    def test_parse_rejects_non_tongue_atom(self) -> None:
        with self.assertRaises(ValueError):
            parse_fixes("L1-S001:absent")

    def test_parse_rejects_missing_colon(self) -> None:
        with self.assertRaises(ValueError):
            parse_fixes("L1-T018")


class ApplyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = {"L1-T018": PRESENT, "L1-T007": ABSENT,
                      "L1-T004": NOT_ASSESSED}

    def test_edit_overrides_and_keeps_model_status(self) -> None:
        r = apply(self.model, {"L1-T018": ABSENT}, "张医生")
        self.assertEqual(r.status["L1-T018"], ABSENT)
        # 原始模型输出必须保留，否则无从回溯
        self.assertEqual(r.model_status["L1-T018"], PRESENT)
        self.assertEqual(len(r.edits), 1)
        self.assertEqual(r.edits[0].before, PRESENT)

    def test_same_state_is_not_an_edit(self) -> None:
        r = apply(self.model, {"L1-T007": ABSENT}, "张医生")
        self.assertFalse(r.changed)

    def test_can_add_atom_model_never_output(self) -> None:
        """模型没有舌绛输出头，医生应当能直接补上。"""
        r = apply(self.model, {"L1-T004": PRESENT}, "张医生")
        self.assertEqual(r.status["L1-T004"], PRESENT)
        self.assertEqual(r.edits[0].before, NOT_ASSESSED)

    def test_audit_dict_is_jsonable(self) -> None:
        import json

        r = apply(self.model, {"L1-T018": ABSENT}, "张医生")
        json.dumps(r.as_dict(), ensure_ascii=False)   # 不抛异常即可


class MergeTest(unittest.TestCase):
    def test_absent_atom_not_fed_to_diagnosis(self) -> None:
        model = {"L1-T018": PRESENT}
        r = apply(model, {"L1-T018": ABSENT}, "张医生")
        got = merge_modality([{"atom_id": "L1-T018", "confidence": 0.99}], [], r)
        self.assertEqual(got, [])

    def test_doctor_added_atom_enters_modality(self) -> None:
        r = apply({"L1-T004": NOT_ASSESSED}, {"L1-T004": PRESENT}, "张医生")
        got = merge_modality([], [], r)
        self.assertEqual([x["atom_id"] for x in got], ["L1-T004"])
        self.assertEqual(got[0]["confidence"], 1.0)

    def test_pulse_is_preserved(self) -> None:
        r = apply({}, {}, "张医生")
        got = merge_modality([], [{"atom_id": "L1-P003", "source": "pulse"}], r)
        self.assertEqual([x["atom_id"] for x in got], ["L1-P003"])


if __name__ == "__main__":
    unittest.main()
