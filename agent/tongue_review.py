# -*- coding: utf-8 -*-
"""医生对舌象识别结果的修正（证据层）。

设计前提：识别本身不够准（舌淡召回 .50、瘀斑 .82），错误会直接传导到证型。
所以把舌象输出当成**可编辑的证据**，而不是既成结论：

  识别层（模型） → 证据层（医生可改，留痕） → 判定层（只消费当前证据）

这里实现中间那层：接收模型的原子状态 + 医生的逐项修正，输出最终状态与审计记录。
**原始模型输出一律保留**，不被修正覆盖——否则既不知道模型哪里弱，
也拿不到"医生修正"这份免费的标注数据。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

PRESENT = "present"
ABSENT = "absent"
NOT_ASSESSED = "not_assessed"
_STATES = {PRESENT, ABSENT, NOT_ASSESSED}


@dataclass
class Edit:
    atom_id: str
    before: str
    after: str

    def as_dict(self) -> dict:
        return {"atom": self.atom_id, "before": self.before, "after": self.after}


@dataclass
class Review:
    status: dict[str, str]                 # 修正后的最终状态
    model_status: dict[str, str]           # 模型原始状态（永不覆盖）
    edits: list[Edit] = field(default_factory=list)
    reviewer: str = ""

    @property
    def changed(self) -> bool:
        return bool(self.edits)

    def summary(self) -> str:
        if not self.edits:
            return ""
        return "、".join(f"{e.atom_id}→{e.after}" for e in self.edits)

    def as_dict(self) -> dict:
        return {
            "reviewer": self.reviewer,
            "edited": self.changed,
            "edits": [e.as_dict() for e in self.edits],
            "model_status": self.model_status,
            "final_status": self.status,
            "at": datetime.now().isoformat(timespec="seconds"),
        }


def parse_fixes(spec: str) -> dict[str, str]:
    """解析 `L1-T018:absent,L1-T007:present`。

    格式写错要立刻报错——静默忽略会让医生以为自己改过了，实际上没生效。
    """
    out: dict[str, str] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"修正格式应为「原子id:状态」，收到 {part!r}")
        atom, state = (x.strip() for x in part.split(":", 1))
        state = state.lower()
        if state not in _STATES:
            raise ValueError(f"未知状态 {state!r}，只能是 present / absent / not_assessed")
        if not atom.startswith("L1-T"):
            raise ValueError(f"{atom!r} 不是舌象原子（应以 L1-T 开头）")
        out[atom] = state
    return out


def apply(model_status: dict[str, str], fixes: dict[str, str],
          reviewer: str = "") -> Review:
    """把医生的修正叠加到模型状态上，返回最终状态与改动清单。"""
    final = dict(model_status)
    edits: list[Edit] = []
    for atom, state in fixes.items():
        before = final.get(atom, NOT_ASSESSED)
        if before == state:
            continue                       # 没变化就不算一次修正
        final[atom] = state
        edits.append(Edit(atom, before, state))
    return Review(status=final, model_status=dict(model_status),
                  edits=edits, reviewer=reviewer)


def merge_modality(atoms: list[dict], pulse: list[dict],
                   review: Review, confidence: float = 1.0) -> list[dict]:
    """按修正后的状态重建 modality 列表。

    只保留 present 的舌象原子；absent 不进判定（但会出现在"已评估、未见"里）。
    """
    keep = {a for a, s in review.status.items() if s == PRESENT}
    conf = {a.get("atom_id"): float(a.get("confidence", confidence)) for a in atoms}
    out = [{"atom_id": aid, "source": "tongue", "confidence": conf.get(aid, confidence)}
           for aid in sorted(keep)]        # 医生补充的原子用 confidence 兜底
    return out + list(pulse)
