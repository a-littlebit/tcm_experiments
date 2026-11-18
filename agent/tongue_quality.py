# -*- coding: utf-8 -*-
"""舌象照片的质量门控。

为什么需要：在这之前系统对输入零检查——模糊、过暗、拍的不是舌头、张嘴不全，
全都照常输出原子，而且输出得很自信。演示时随手传一张非舌头照片就会被击穿。

只判断"能不能用"，不做修正：

  reject  拒绝出原子（太小 / 找不到舌体 / 严重失焦）
  warn    出原子但必须告知医生结果可能不可靠（偏暗偏亮 / 偏色 / 略糊 / 舌体偏小）
  ok      正常

阈值来自实测（`eval/calib_quality.py`）而非拍脑袋：
在 400 张真实舌象上取分位数，并用合成退化验证能否分得开。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---- 阈值：见 eval/calib_quality.md 的标定记录 ----
# 清晰度阈值不是凭观感定的，而是按**模型精度**反推：
#   高斯模糊 σ=0/1/2/3/4 → 四轴准确率 .773/.771/.731/.676/.615
#   对应清晰度中位数 56.5 / 9.2 / 2.9 / 2.0 / 1.8
# 即 σ≥2（掉 4pp 起）才该拦，σ=1（无影响）不必报。见 eval/calib_quality.md。
MIN_SIDE = 150          # 短边硬下限：再小放大也没有信息
MIN_SIDE_WARN = 260     # 低于此提示"分辨率偏低"（不影响判定，只提示）
AREA_REJECT = 0.012      # 舌体连通域占画面比例下限（真实舌象 p1≈0，宁松勿误杀）
AREA_WARN = 0.08        # 低于此提醒"舌体偏小/距离偏远"
LAP_REJECT = 2.5        # ≈σ≥2.5，四轴准确率已掉 6pp 以上
LAP_WARN = 6.0          # ≈σ≥1.5，轻微失焦
V_DARK = 55.0           # 亮度下限（真实 p1=80）
V_BRIGHT = 215.0        # 亮度上限（真实 p95=190）
BLOWOUT_WARN = 0.10     # 高光过曝面积
CAST_BASE = 1.30        # 真实舌象 R/B 中位数；偏色按相对它计算
CAST_WARN = 0.30        # |ln((R/B)/1.30)|，约对应 R/B 出 [0.96, 1.76]
CENTER_WARN = 0.36      # 舌体中心偏离画面中心的归一化距离

_FACE = 512             # 度量前把短边缩到 512，够用且快


@dataclass
class Quality:
    level: str                     # ok / warn / reject
    score: float                   # 0~1
    issues: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.level != "reject"

    def message(self) -> str:
        return "；".join(i["message"] for i in self.issues)


def _imread(path: str | Path) -> np.ndarray | None:
    """cv2.imread 在 Windows 上读不了中文路径，用 imdecode 绕过。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:
        return None
    return img


def _tongue_mask(bgr: np.ndarray) -> np.ndarray:
    """舌体掩膜：HSV 红/粉色 + 形态学闭运算 + 取最大连通域。

    只用"红色像素占比"会把口红、红色台面也算进来；取最大连通域并要求
    它足够大、足够"实"，才像一条舌头。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = (((h <= 12) | (h >= 168)) & (s >= 45) & (v >= 45)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((lab == idx).astype(np.uint8)) * 255


def check(path: str | Path) -> Quality:
    raw = _imread(path)
    if raw is None:
        return Quality("reject", 0.0,
                       [{"code": "unreadable", "message": "图片无法读取，请检查格式",
                         "severity": "reject"}], {})
    h0, w0 = raw.shape[:2]
    scale = _FACE / max(1, min(h0, w0))
    img = (cv2.resize(raw, (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1 else raw)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_v = float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2].mean())
    blowout = float((gray >= 250).mean())
    r_mean = float(img[..., 2].mean()) + 1e-6
    b_mean = float(img[..., 0].mean()) + 1e-6
    cast = float(np.log((r_mean / b_mean) / CAST_BASE))

    mask = _tongue_mask(img)
    area = float((mask > 0).mean())
    if area > 0:
        ys, xs = np.nonzero(mask)
        cx, cy = xs.mean() / img.shape[1], ys.mean() / img.shape[0]
        off = float(np.hypot(cx - 0.5, cy - 0.5))
    else:
        off = 1.0

    issues: list[dict] = []

    def add(code: str, msg: str, sev: str) -> None:
        issues.append({"code": code, "message": msg, "severity": sev})

    if min(w0, h0) < MIN_SIDE:
        add("too_small", f"图片太小（{w0}×{h0}，短边需 ≥{MIN_SIDE}），请重拍", "reject")
    elif min(w0, h0) < MIN_SIDE_WARN:
        add("low_res", f"分辨率偏低（{w0}×{h0}），细节可能不足", "warn")
    if area < AREA_REJECT:
        add("no_tongue", f"未找到舌体（最大舌色区域仅占 {area:.0%}），"
                         f"请正对光、张口伸舌拍摄", "reject")
    elif area < AREA_WARN:
        add("tongue_small", f"舌体偏小（占画面 {area:.0%}），可能距离偏远", "warn")
    if lap_var < LAP_REJECT:
        add("blur", f"图像严重模糊（清晰度 {lap_var:.0f}），请对焦后重拍", "reject")
    elif lap_var < LAP_WARN:
        add("blur_soft", f"图像略糊（清晰度 {lap_var:.0f}），识别可能不准", "warn")
    if mean_v < V_DARK:
        add("dark", f"光线偏暗（亮度 {mean_v:.0f}/255），建议补光", "warn")
    elif mean_v > V_BRIGHT:
        add("bright", f"画面过亮（亮度 {mean_v:.0f}/255），可能过曝", "warn")
    if blowout > BLOWOUT_WARN:
        add("overexposed", f"高光过曝面积 {blowout:.0%}，舌面细节可能丢失", "warn")
    if abs(cast) > CAST_WARN:
        side = "偏暖" if cast > 0 else "偏冷"
        add("color_cast",
            f"画面明显{side}（R/B={np.exp(cast) * CAST_BASE:.2f}，"
            f"自然值约 {CAST_BASE:.2f}），苔色判断可能偏差", "warn")
    if area >= AREA_REJECT and off > CENTER_WARN:
        add("off_center", "舌体偏离画面中心，边缘可能被裁切", "warn")

    level = "reject" if any(i["severity"] == "reject" for i in issues) else (
        "warn" if issues else "ok")

    s_lap = min(1.0, lap_var / 120.0)
    s_lum = max(0.0, 1.0 - abs(mean_v - 135.0) / 135.0)
    s_area = min(1.0, area / 0.45)
    score = float((max(s_lap, 1e-3) * max(s_lum, 1e-3) * max(s_area, 1e-3)) ** (1 / 3))
    if level == "reject":
        score = min(score, 0.25)

    return Quality(level=level, score=round(score, 3), issues=issues,
                   metrics={"size": [w0, h0],
                            "laplacian_var": round(lap_var, 1),
                            "mean_v": round(mean_v, 1),
                            "blowout": round(blowout, 3),
                            "tongue_area": round(area, 3),
                            "off_center": round(off, 3),
                            "rb_ratio": round(float(np.exp(cast) * CAST_BASE), 3)})
