# -*- coding: utf-8 -*-
"""质量门控的边界测试。

用合成图把三类判定钉住：太小 / 不是舌头 / 靠谱的舌头照片。
真实数据的分布与合成退化见 eval/calib_quality.md。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.tongue_quality import check


def _write(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    buf.tofile(str(path))


def _tongue_like(size: int = 520, base: int = 150) -> np.ndarray:
    """灰底 + 粉红椭圆 + 纹理，模拟一张合格的舌象照片。

    base 不要太高：太亮会让后续的"加暖"测试把红通道顶到 255 而截断，
    色偏反而变小，测不出东西。
    """
    img = np.full((size, size, 3), base, np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 4, size // 3),
                0, 0, 360, (115, 90, 165), -1)           # BGR 粉红
    noise = np.random.default_rng(0).normal(0, 18, img.shape)
    return (img.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)


class QualityGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_good_photo_passes(self) -> None:
        p = self.tmp / "good.jpg"
        _write(p, _tongue_like())
        q = check(p)
        self.assertEqual(q.metrics["tongue_area"] > 0, True)
        self.assertNotEqual(q.level, "reject", q.message())
        self.assertEqual([i["code"] for i in q.issues if i["severity"] == "reject"], [])

    def test_tiny_photo_rejected(self) -> None:
        p = self.tmp / "tiny.jpg"
        _write(p, cv2.resize(_tongue_like(), (120, 120)))
        q = check(p)
        self.assertEqual(q.level, "reject")
        self.assertIn("too_small", [i["code"] for i in q.issues])

    def test_non_tongue_rejected(self) -> None:
        """均匀灰面：找不到舌体，必须拒绝而不是硬猜。"""
        p = self.tmp / "gray.jpg"
        _write(p, np.full((600, 600, 3), 150, np.uint8))
        q = check(p)
        self.assertEqual(q.level, "reject")
        self.assertIn("no_tongue", [i["code"] for i in q.issues])

    def test_blur_flagged(self) -> None:
        p = self.tmp / "blur.jpg"
        _write(p, cv2.GaussianBlur(_tongue_like(), (0, 0), 4))
        q = check(p)
        codes = [i["code"] for i in q.issues]
        self.assertTrue(any(c.startswith("blur") for c in codes),
                        f"重模糊应被标记，实际 {codes}")

    def test_warm_light_flagged_but_not_rejected(self) -> None:
        img = _tongue_like(base=150).astype(np.float32)
        img[..., 2] *= 1.30      # BGR：抬红
        img[..., 0] *= 0.72
        p = self.tmp / "warm.jpg"
        _write(p, img.clip(0, 255).astype(np.uint8))
        q = check(p)
        self.assertEqual(q.level, "warn")
        self.assertIn("color_cast", [i["code"] for i in q.issues])


if __name__ == "__main__":
    unittest.main()
