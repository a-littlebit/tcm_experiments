"""证型推断。

严格实现指南判据（主症≥2 且 次症≥2）后做档内排序，舌脉按项级 cap 归一化。
本模块为纯函数：输入 SymptomHit[]，输出 SyndromeCandidate[]，不做 I/O。
"""

from __future__ import annotations

from .models import EvidenceItem, SymptomHit, SyndromeCandidate
from .store import Knowledge

# 档内排序权重（见设计文档 4.2）
W_PRIMARY = 0.40
W_SECONDARY = 0.35
W_TONGUE_PULSE = 0.25
# 舌与脉同时来自多模态时的排序加成（不对外称置信度）
MULTIMODAL_BONUS = 0.10
# 复合证判定阈值
COMPOSITE_GAP = 0.10


def _hits_by_atom(hits: list[SymptomHit]) -> dict[str, list[SymptomHit]]:
    out: dict[str, list[SymptomHit]] = {}
    for h in hits:
        out.setdefault(h.atom_id, []).append(h)
    return out


def _effective_cap(kb: Knowledge, atom_id: str, by_atom: dict[str, list[SymptomHit]]) -> float:
    """证据来源决定 cap：自述/点选按 1.0，多模态按模型能力。

    若该项是患者自己说出来或点选的，限制不在模型识别能力，而在信息是否存在，
    因此不能用模型的 recognition_cap 打折（见设计文档 4.2 末段）。
    """
    seen = by_atom.get(atom_id)
    if seen and any(h.source in ("text", "click") for h in seen):
        return 1.0
    return kb.recognition_cap(atom_id)


def _ref_atoms(kb: Knowledge, ref: dict, strict_groups: bool = False) -> list[str]:
    if "atom" in ref:
        return [ref["atom"]]
    atoms = list(kb.groups[ref["group"]]["atoms"])
    return atoms[:1] if strict_groups else atoms


def _eval_item(kb: Knowledge, item: dict, by_atom: dict[str, list[SymptomHit]],
               strict_groups: bool = False) -> EvidenceItem:
    """一项判据是否满足：alternatives 之间取或，组内原子取或。"""
    matched: list[str] = []
    satisfied_by: list[str] = []
    for ref in item.get("alternatives", []):
        atoms = _ref_atoms(kb, ref, strict_groups)
        present = [a for a in atoms if a in by_atom]
        matched.extend(atoms)
        if present:
            satisfied_by.extend(present)
    return EvidenceItem(
        kind="primary",
        no=item.get("no", 0),
        text=item.get("text", ""),
        satisfied=bool(satisfied_by),
        src=item.get("src", ""),
        matched_atoms=sorted(set(matched)),
        satisfied_by=sorted(set(satisfied_by)),
        missing=[kb.atom(a)["name"] for a in sorted(set(matched) - set(satisfied_by))],
    )


def _eval_tongue_pulse(
    kb: Knowledge,
    color: dict,
    coating: dict,
    pulse: dict,
    by_atom: dict[str, list[SymptomHit]],
) -> tuple[list[EvidenceItem], float]:
    """舌色/苔/脉三项。项级 cap = 该项原子有效 cap 的最小值。"""
    entries: list[EvidenceItem] = []
    caps: list[float] = []
    hits_flag: list[int] = []

    for kind, spec in (("tongue", color), ("tongue", coating), ("pulse", pulse)):
        atoms = spec["atoms"]
        present = [a for a in atoms if a in by_atom]
        satisfied = len(present) == len(atoms)
        caps.append(min(_effective_cap(kb, a, by_atom) for a in atoms))
        hits_flag.append(1 if satisfied else 0)
        entries.append(EvidenceItem(
            kind=kind,  # type: ignore[arg-type]
            no=0,
            text=spec.get("text", ""),
            satisfied=satisfied,
            src=spec.get("src", ""),
            matched_atoms=list(atoms),
            satisfied_by=present,
            missing=[kb.atom(a)["name"] for a in atoms if a not in present],
        ))

    total = sum(caps)
    ratio = (sum(h * c for h, c in zip(hits_flag, caps)) / total) if total else 0.0
    return entries, ratio


def diagnose(hits: list[SymptomHit], kb: Knowledge,
             strict_groups: bool = False) -> list[SyndromeCandidate]:
    """返回按得分排序的证型候选（含 excluded，由调用方决定是否展示）。"""
    by_atom = _hits_by_atom(hits)
    out: list[SyndromeCandidate] = []

    # 归一分母取全数据集的上限，而不是每个证型自己的项数：
    # 用自身项数会让次症少的证型（如 3 项）天然占优，跨证型不可比；
    # 用固定 5 又会让 3 项主症的证型永远拿不到满分。
    # 取全局上限两头都兼顾：当前数据下与固定 2/5 完全等价，扩展后自动适配。
    all_syn = kb.syndromes["syndromes"]
    n_primary_max = max((len(x["primary"]) for x in all_syn), default=2) or 2
    n_secondary_max = max((len(x["secondary"]) for x in all_syn), default=5) or 5

    for syn in kb.syndromes["syndromes"]:
        evidence: list[EvidenceItem] = []

        primary_items = []
        for item in syn["primary"]:
            ev = _eval_item(kb, item, by_atom, strict_groups)
            ev.kind = "primary"
            evidence.append(ev)
            primary_items.append(ev)

        secondary_items = []
        for item in syn["secondary"]:
            ev = _eval_item(kb, item, by_atom, strict_groups)
            ev.kind = "secondary"
            evidence.append(ev)
            secondary_items.append(ev)

        tp_entries, t_ratio = _eval_tongue_pulse(
            kb,
            syn["tongue"]["color"],
            syn["tongue"]["coating"],
            syn["pulse"],
            by_atom,
        )
        evidence.extend(tp_entries)

        m = sum(1 for e in primary_items if e.satisfied)
        s = sum(1 for e in secondary_items if e.satisfied)

        if m >= 2 and s >= 2:
            tier = "confirmed"
        elif m >= 2 or s >= 2:
            tier = "suspected"
        else:
            tier = "excluded"

        score = (W_PRIMARY * (m / n_primary_max)
                 + W_SECONDARY * (s / n_secondary_max)
                 + W_TONGUE_PULSE * t_ratio)

        notes: list[str] = []
        # 多模态加成：舌色与脉象同时来自多模态
        color_atoms = set(syn["tongue"]["color"]["atoms"])
        pulse_atoms = set(syn["pulse"]["atoms"])
        has_tongue_model = any(
            a in color_atoms for a in by_atom
            if any(h.is_objective for h in by_atom[a])
        )
        has_pulse_model = any(
            a in pulse_atoms for a in by_atom
            if any(h.is_objective for h in by_atom[a])
        )
        if has_tongue_model and has_pulse_model:
            score += MULTIMODAL_BONUS
            notes.append("舌象与脉象证据均来自多模态，排序加分 +0.10")

        missing_for_confirm: list[str] = []
        if tier == "suspected":
            miss_p = [e.text for e in primary_items if not e.satisfied]
            miss_s = [e.text for e in secondary_items if not e.satisfied]
            if m < 2:
                need = 2 - m
                missing_for_confirm.append(
                    f"主症缺 {need} 项：{'、'.join(miss_p[:need]) or '（无可用项）'}"
                )
            if s < 2:
                need = 2 - s
                missing_for_confirm.append(
                    f"次症缺 {need} 项：{'、'.join(miss_s[:need]) or '（无可用项）'}"
                )

        if t_ratio == 0 and any(not e.satisfied for e in tp_entries):
            notes.append("舌脉证据不足，本标准下判定以问诊为主")

        out.append(SyndromeCandidate(
            syndrome_id=syn["id"],
            name=syn["name"],
            tier=tier,
            score=round(score, 4),
            m=m,
            s=s,
            t_ratio=round(t_ratio, 4),
            diseases=[d["name"] for d in syn.get("diseases") or []],
            sources=list(syn.get("sources") or []),
            evidence=evidence,
            missing_for_confirm=missing_for_confirm,
            notes=notes,
        ))

    # 先按档位（confirmed > suspected > excluded），档内按得分降序
    tier_rank = {"confirmed": 0, "suspected": 1, "excluded": 2}
    out.sort(key=lambda c: (tier_rank[c.tier], -c.score))
    return out


def detect_composite(candidates: list[SyndromeCandidate]) -> list[tuple[str, str]]:
    """两个证型同进 confirmed 且分差 < COMPOSITE_GAP 时，判为可能复合证。"""
    confirmed = [c for c in candidates if c.tier == "confirmed"]
    pairs: list[tuple[str, str]] = []
    for i in range(len(confirmed)):
        for j in range(i + 1, len(confirmed)):
            if abs(confirmed[i].score - confirmed[j].score) < COMPOSITE_GAP:
                pairs.append((confirmed[i].name, confirmed[j].name))
    return pairs
