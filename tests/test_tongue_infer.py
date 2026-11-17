# -*- coding: utf-8 -*-
"""舌象推理接入的单测。

跑法：
    uv run python -m unittest tests.test_tongue_infer -v

分两类：
1. 不依赖 torch 的静态校验（标签表与知识库一致、缺模型时优雅降级）
2. 依赖模型文件的端到端（没有 torch / 没有权重时自动 skip）
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from agent.store import load_knowledge
from agent.tongue_infer import (ATOM_NAME, AXES, BINARIES, available,
                                model_dir, predict_atoms)

KB = load_knowledge()
SAMPLE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "tongue_probe" / "full"


class TestLabelTable(unittest.TestCase):
    def test_atoms_exist_in_knowledge(self):
        """推理端输出的每个 atom_id 都必须是知识库里真实存在的舌象原子。"""
        for atom in [a for ids in AXES.values() for a in ids if a != "L1-T998"] + BINARIES:
            self.assertIn(atom, KB.symptoms, f"{atom} 不在 L1 症状表")
            self.assertEqual(ATOM_NAME[atom], KB.atom(atom)["name"],
                             f"{atom} 名称与知识库不一致")

    def test_axis_order_matches_training(self):
        """head 的顺序即训练时的类别顺序，错了会静默错位。"""
        self.assertEqual(AXES["color"],
                         ["L1-T001", "L1-T002", "L1-T003", "L1-T004", "L1-T005"])
        self.assertEqual(AXES["coat_color"], ["L1-T013", "L1-T014", "L1-T015"])
        self.assertEqual(AXES["thickness"], ["L1-T016", "L1-T017"])
        self.assertEqual(AXES["greasy"][0], "L1-T018")
        self.assertEqual(len(BINARIES), 8)


class TestDegrade(unittest.TestCase):
    def test_missing_dir_returns_reason(self):
        """模型目录不存在时不能抛异常，要返回原因让上层降级。"""
        old = os.environ.get("TCM_TONGUE_DIR")
        os.environ["TCM_TONGUE_DIR"] = str(Path(__file__).parent / "__no_such_dir__")
        try:
            import importlib

            import agent.tongue_infer as ti
            importlib.reload(ti)
            ok, why = ti.available()
            self.assertFalse(ok)
            self.assertIn("缺少模型文件", why)
        finally:
            if old is None:
                os.environ.pop("TCM_TONGUE_DIR", None)
            else:
                os.environ["TCM_TONGUE_DIR"] = old
            import importlib

            import agent.tongue_infer as ti2
            importlib.reload(ti2)

    def test_model_dir_env_override(self):
        old = os.environ.get("TCM_TONGUE_DIR")
        os.environ["TCM_TONGUE_DIR"] = "D:/tmp/tongue"
        try:
            self.assertEqual(Path(model_dir()), Path("D:/tmp/tongue"))
        finally:
            if old is None:
                os.environ.pop("TCM_TONGUE_DIR", None)
            else:
                os.environ["TCM_TONGUE_DIR"] = old


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok, why = available()
        if not ok:
            raise unittest.SkipTest(f"推理不可用：{why}")
        imgs = sorted(SAMPLE_DIR.rglob("*.jpg")) if SAMPLE_DIR.exists() else []
        if not imgs:
            raise unittest.SkipTest("没有样例图片（.cache/tongue_probe）")
        cls.img = str(imgs[0])

    def test_output_shape(self):
        atoms = predict_atoms(self.img)
        self.assertIsInstance(atoms, list)
        for a in atoms:
            self.assertEqual(set(a), {"atom_id", "name", "confidence"})
            self.assertIn(a["atom_id"], KB.symptoms)
            self.assertTrue(0.0 <= a["confidence"] <= 1.0)

    def test_no_cap_zero_atoms(self):
        """cap=0 的原子（模型无输出头或实测不可用）不得出现在结果里。"""
        atoms = predict_atoms(self.img, with_shape=True)
        for a in atoms:
            self.assertGreater(KB.recognition_cap(a["atom_id"]), 0.0,
                               f"{a['atom_id']} cap=0 却被输出")

    def test_threshold_filters(self):
        loose = predict_atoms(self.img, threshold=0.0)
        strict = predict_atoms(self.img, threshold=0.99)
        self.assertGreaterEqual(len(loose), len(strict))


if __name__ == "__main__":
    unittest.main()
