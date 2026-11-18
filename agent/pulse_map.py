# -*- coding: utf-8 -*-
"""脉象仪报告 → 系统内部脉象原子。

设备（本地服务 + 前端 SDK）输出的是一组脉象名称，并带左右手寸关尺的分部结果。
本模块只做**整体脉象**的映射：

  - 「平」= 正常脉，不对应任何原子（等价于"未见异常脉象"）
  - 「平细」「平滑」= 接近正常但偏细/偏滑，映射到对应原子
  - 复合脉「沉细」「弦滑」按字拆开，得到多个原子
  - 认不出的名称不抛异常，收进 unmapped 由调用方提示

**分部结果（左右手寸关尺）暂不参与判定**：现有 23 个证型的判据都是"整体脉象"，
没有按部位分候脏腑的条目。原始报告仍应留档（`--pulse-raw`），
将来做寸关尺分候时才有数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# 单字名 → 原子。顺序即解析优先级。
CHAR_TO_ATOM = {
    "弦": "L1-P001",
    "细": "L1-P002",
    "滑": "L1-P003",
    "弱": "L1-P004",
    "沉": "L1-P005",
    "数": "L1-P006",
    "迟": "L1-P007",
    "浮": "L1-P008",
    "实": "L1-P009",
    "软": "L1-P010",
    "濡": "L1-P010",      # 濡脉与软脉同类（浮细而软）
    "虚": "L1-P004",      # "脉虚"在设备口径里按无力处理
}

# 整词特例：不由单字规则推导的写法
WORD_TO_ATOMS = {
    "平": [],                     # 正常脉 → 不加任何原子
    "正常": [],
    "平细": ["L1-P002"],
    "平滑": ["L1-P003"],
    "平弦": ["L1-P001"],
    "沉细": ["L1-P005", "L1-P002"],
    "沉弦": ["L1-P005", "L1-P001"],
    "弦滑": ["L1-P001", "L1-P003"],
    "弦数": ["L1-P001", "L1-P006"],
    "滑数": ["L1-P003", "L1-P006"],
    "细数": ["L1-P002", "L1-P006"],
    "沉迟": ["L1-P005", "L1-P007"],
    "细弱": ["L1-P002", "L1-P004"],
}

NORMAL_LABELS = {"平", "正常", "平脉"}


@dataclass
class PulseMap:
    atoms: list[str] = field(default_factory=list)      # 去重后的原子 id
    normal: bool = False                                # 设备是否报了"平"
    unmapped: list[str] = field(default_factory=list)    # 认不出的名称
    used: dict[str, list[str]] = field(default_factory=dict)  # 名称 → 原子

    def as_dict(self) -> dict:
        return {"atoms": self.atoms, "normal": self.normal,
                "unmapped": self.unmapped, "mapping": self.used}


def map_label(label: str) -> tuple[list[str], bool]:
    """单个名称 → (原子列表, 是否"平")。认不出返回 ([], False)。"""
    s = (label or "").strip().replace("脉", "").replace("、", "").replace(",", "")
    if not s:
        return [], False
    if s in NORMAL_LABELS:
        return [], True
    if s in WORD_TO_ATOMS:
        return list(WORD_TO_ATOMS[s]), False
    out: list[str] = []
    for ch in s:                       # 复合脉按字拆
        aid = CHAR_TO_ATOM.get(ch)
        if aid and aid not in out:
            out.append(aid)
    return out, False


def map_labels(labels: list[str] | str) -> PulseMap:
    if isinstance(labels, str):
        labels = [x for x in labels.replace("，", ",").replace("、", ",").split(",")]
    res = PulseMap()
    for lab in labels:
        lab = (lab or "").strip()
        if not lab:
            continue
        atoms, is_normal = map_label(lab)
        if is_normal:
            res.normal = True
            res.used[lab] = []
            continue
        if not atoms:
            res.unmapped.append(lab)
            continue
        res.used[lab] = atoms
        for a in atoms:
            if a not in res.atoms:
                res.atoms.append(a)
    return res
