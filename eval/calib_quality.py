# -*- coding: utf-8 -*-
"""质量门控的阈值标定（py310 运行，需要 cv2）。

做的事：
1. 在真实舌象上统计各指标的分布 → 取分位数定阈值下限
2. 制造合成退化（模糊/偏暗/过曝/过小/非舌头），验证规则能否分开
3. 输出 markdown 记录，供 agent/tongue_quality.py 的阈值引用

    /d/workspace/env/miniconda3/envs/py310/python.exe eval/calib_quality.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from agent.tongue_quality import check  # noqa: E402

PROBE = ROOT / ".cache" / "tongue_probe" / "full" / "舌象"
OUT = ROOT / "eval" / "calib_quality.md"
TMP = ROOT / ".cache" / "quality_tmp"
N_REAL = 400


def real_images() -> list[Path]:
    imgs = sorted(PROBE.rglob("*.jpg"))
    random.Random(0).shuffle(imgs)
    return imgs[:N_REAL]


def degrade(src: Path, kind: str, dst: Path) -> None:
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if kind == "blur2":
        img = cv2.GaussianBlur(img, (0, 0), 2.0)
    elif kind == "blur4":
        img = cv2.GaussianBlur(img, (0, 0), 4.0)
    elif kind == "dark":
        img = (img.astype(np.float32) * 0.45).clip(0, 255).astype(np.uint8)
    elif kind == "bright":
        img = (img.astype(np.float32) * 1.35 + 40).clip(0, 255).astype(np.uint8)
    elif kind == "tiny":
        img = cv2.resize(img, (150, 150), interpolation=cv2.INTER_AREA)
    elif kind == "small_tongue":
        # 舌体只占一小块：缩到 35% 后贴到灰底
        canvas = np.full((h, w, 3), 210, np.uint8)
        nh, nw = int(h * 0.35), int(w * 0.35)
        y, x = (h - nh) // 2, (w - nw) // 2
        canvas[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh))
        img = canvas
    elif kind == "no_tongue":
        # 抹掉红色：色相整体推到 100（绿蓝区），模拟"拍的不是舌头"
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int16) + 90) % 180
        hsv[..., 1] = (hsv[..., 1] * 0.6).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    elif kind == "warm":
        f = img.astype(np.float32)
        f[..., 2] *= 1.22   # BGR：R 在最后一维
        f[..., 0] *= 0.82
        img = f.clip(0, 255).astype(np.uint8)
    cv2.imencode(".jpg", img)[1].tofile(str(dst))


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    imgs = real_images()
    print(f"真实舌象 {len(imgs)} 张")

    rows = [check(p) for p in imgs]
    def q(vals, p):
        return float(np.percentile(vals, p))

    lap = [r.metrics["laplacian_var"] for r in rows]
    lum = [r.metrics["mean_v"] for r in rows]
    area = [r.metrics["tongue_area"] for r in rows]
    rb = [r.metrics["rb_ratio"] for r in rows]
    off = [r.metrics["off_center"] for r in rows]

    print("\n真实舌象指标分布（用来定阈值下限）")
    for name, v in (("清晰度", lap), ("亮度", lum), ("舌体面积", area),
                    ("R/B", rb), ("偏心距", off)):
        print(f"  {name:8s} p1={q(v,1):7.1f} p5={q(v,5):7.1f} "
              f"中位={q(v,50):7.1f} p95={q(v,95):7.1f}")

    lvl = {"ok": 0, "warn": 0, "reject": 0}
    for r in rows:
        lvl[r.level] += 1
    print(f"\n真实舌象判定：{lvl}（reject 应接近 0，warn 不宜过高）")
    codes: dict[str, int] = {}
    for r in rows:
        for i in r.issues:
            codes[i["code"]] = codes.get(i["code"], 0) + 1
    print(f"  触发原因：{codes}")

    print("\n合成退化（各取 40 张）")
    sample = imgs[:40]
    table = []
    for kind in ("blur2", "blur4", "dark", "bright", "tiny",
                 "small_tongue", "no_tongue", "warm"):
        c = {"ok": 0, "warn": 0, "reject": 0}
        for i, src in enumerate(sample):
            dst = TMP / f"{kind}_{i}.jpg"
            degrade(src, kind, dst)
            c[check(dst).level] += 1
        table.append((kind, c))
        print(f"  {kind:14s} ok={c['ok']:3d} warn={c['warn']:3d} reject={c['reject']:3d}")

    OUT.write_text(
        "# 质量门控阈值标定\n\n"
        f"- 真实舌象 **{len(imgs)}** 张（百度集随机抽样，种子 0）\n"
        f"- 判定分布：ok {lvl['ok']} / warn {lvl['warn']} / reject {lvl['reject']}\n"
        f"- 触发原因：{codes}\n\n"
        "## 真实舌象指标分位\n\n"
        "| 指标 | p1 | p5 | 中位 | p95 |\n|---|---|---|---|---|\n"
        f"| 清晰度（拉普拉斯方差） | {q(lap,1):.0f} | {q(lap,5):.0f} | {q(lap,50):.0f} | {q(lap,95):.0f} |\n"
        f"| 亮度 | {q(lum,1):.0f} | {q(lum,5):.0f} | {q(lum,50):.0f} | {q(lum,95):.0f} |\n"
        f"| 舌体面积占比 | {q(area,1):.3f} | {q(area,5):.3f} | {q(area,50):.3f} | {q(area,95):.3f} |\n"
        f"| R/B 比 | {q(rb,1):.2f} | {q(rb,5):.2f} | {q(rb,50):.2f} | {q(rb,95):.2f} |\n\n"
        "## 合成退化下的判定\n\n"
        "| 退化 | ok | warn | reject |\n|---|---|---|---|\n"
        + "".join(f"| {k} | {c['ok']} | {c['warn']} | {c['reject']} |\n"
                  for k, c in table),
        encoding="utf-8")
    print(f"\n已写 {OUT}")


if __name__ == "__main__":
    main()
