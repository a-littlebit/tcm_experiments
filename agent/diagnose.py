"""证型推断。

严格实现指南判据（主症≥2 且 次症≥2）后做档内排序，舌脉按项级 cap 归一化。
本模块为纯函数：输入 SymptomHit[]，输出 SyndromeCandidate[]，不做 I/O。
"""

from __future__ import annotations

from .models import CompositeHint, EvidenceItem, SymptomHit, SyndromeCandidate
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
    specs: list[tuple[str, dict]],
    by_atom: dict[str, list[SymptomHit]],
) -> tuple[list[EvidenceItem], float]:
    """舌色 / 苔 / 舌形 / 脉。返回 (证据项, t_ratio)。

    项级 cap = 该项原子有效 cap 的最小值；t_ratio 是各项的加权平均，
    因此项数不同不影响可比性。

    两类特殊项：
    - atoms 为空（如原文只规定舌质未规定舌苔）：跳过，不参与打分
    - optional=True（如「或有齿痕」「或有裂纹」）：只在患者确实具备时才计入，
      缺失不扣分——指南用的是「或」，不是必要条件
    """
    entries: list[EvidenceItem] = []
    caps: list[float] = []
    hits_flag: list[int] = []

    for kind, spec in specs:
        atoms = spec.get("atoms") or []
        if not atoms:
            continue

        present = [a for a in atoms if a in by_atom]
        # match 字段此前只声明未实现，一律按"全部命中"判定。
        # 后果：「舌淡或红」这种析取项永远不可能满足（S-14 的舌色项就是如此），
        # 「脉细或数」也会被当成必须同时有细和数。这里按 spec 实现。
        match = str(spec.get("match") or "all").lower()
        satisfied = bool(present) if match == "any" else len(present) == len(atoms)

        if spec.get("optional") and not present:
            # 可选特征缺失不计分也不扣分，仅在医生端留一行说明
            entries.append(EvidenceItem(
                kind=kind, no=0, text=spec.get("text", ""), satisfied=False,
                src=spec.get("src", ""), matched_atoms=list(atoms),
                satisfied_by=[], missing=[],
            ))
            continue

        caps.append(min(_effective_cap(kb, a, by_atom) for a in atoms))
        hits_flag.append(1 if satisfied else 0)
        entries.append(EvidenceItem(
            kind=kind, no=0, text=spec.get("text", ""), satisfied=satisfied,
            src=spec.get("src", ""), matched_atoms=list(atoms),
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

    # 归一口径：按指南阈值（主症 2 项、次症 5 项）归一并截顶 1.0。
    #
    # 为什么不用"证型自身项数"：会让条目少的证型天然占优（2/2 永远满分）。
    # 为什么不用"全数据集上限"：合并后主症最多 4 项，所有证型都被压到 m/4，
    #   2 项主症的证型永远拿不到满分。
    # 按阈值归一 + 截顶：命中 2 项主症即视为主症证据充分（与指南判据一致），
    #   超出部分不再加分——"满足 4 项"不等于"比满足 2 项更确定"，指南本身是二分判据。
    PRIMARY_REF = 2.0
    SECONDARY_REF = 5.0

    for syn in kb.syndromes["syndromes"]:
        evidence: list[EvidenceItem] = []

        # 没有 alternatives 的判据项永远无法满足，必须排除在计分之外：
        # 否则它既把证型永久卡在 suspected（如 S-09 的「胃痛日久不愈」），
        # 又会在追问里被当成"永远缺的一项"反复问。
        # 保留在 evidence 里供医生端查看，但不计分、不当追问。
        unjudgeable: list[str] = []

        primary_items = []
        for item in syn["primary"]:
            ev = _eval_item(kb, item, by_atom, strict_groups)
            ev.kind = "primary"
            evidence.append(ev)
            if not item.get("alternatives"):
                unjudgeable.append(item.get("text", ""))
                continue
            primary_items.append(ev)

        secondary_items = []
        for item in syn["secondary"]:
            ev = _eval_item(kb, item, by_atom, strict_groups)
            ev.kind = "secondary"
            evidence.append(ev)
            if not item.get("alternatives"):
                unjudgeable.append(item.get("text", ""))
                continue
            secondary_items.append(ev)

        tp_entries, t_ratio = _eval_tongue_pulse(
            kb,
            [
                ("tongue", syn["tongue"]["color"]),
                ("tongue", syn["tongue"]["coating"]),
                ("tongue", syn["tongue"].get("shape") or {}),
                ("pulse", syn["pulse"]),
            ],
            by_atom,
        )
        evidence.extend(tp_entries)

        # 按原子去重后计数：判据并集会产生措辞不同但指向同一原子的条目
        # （如 CG 的「大便干结」与 GERD 的「大便干燥」都映射 L1-S026），
        # 不去重会把同一临床事实算成两项，虚增命中数、抬高档位。
        used_atoms: set[str] = set()

        def count_hits(items: list) -> int:
            n = 0
            for e in items:
                if not e.satisfied:
                    continue
                fresh = set(e.satisfied_by) - used_atoms
                if not fresh:
                    continue
                used_atoms.update(fresh)
                n += 1
            return n

        m = count_hits(primary_items)
        s = count_hits(secondary_items)

        # 判据门槛默认「主症≥2 且 次症≥2」（三份文档通用规则）。
        # 极少数证型原文只列 1 项主症（如 CG-2023 的胃络瘀阻），
        # 可在证型上用 gate 覆盖，并必须在 note 里说明这是结构适配而非放宽判据。
        gate = syn.get("gate") or {}
        min_p = gate.get("min_primary", 2)
        min_s = gate.get("min_secondary", 2)

        # 疑似还需要「至少两项证据」。标准证型天然满足（m≥2 或 s≥2 已是两项），
        # 但被放宽过主症门槛的 S-09（min_primary=1）会因 m=1、s=0 就进 suspected ——
        # 单凭一个「胃脘痞满」就成候选，是它挤占 top3 的主因。
        if m >= min_p and s >= min_s:
            tier = "confirmed"
        elif (m + s) >= 2 and (m >= min_p or s >= min_s):
            tier = "suspected"
        else:
            tier = "excluded"

        # 标准判据是「主症≥2」。若某证型因原文结构只列 1 项主症而被放宽到 min_primary=1，
        # 那么它在 m<2 时属于「靠放宽进的档」，排序时让位于达标门槛正常的候选。
        # 放宽本身不改（它忠实于原文），改的是谁该排在前面。
        gate_relaxed = bool(gate) and m < 2

        p_ratio = min(m / PRIMARY_REF, 1.0)
        s_ratio = min(s / SECONDARY_REF, 1.0)
        score = (W_PRIMARY * p_ratio
                 + W_SECONDARY * s_ratio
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
        # 不只是 suspected 才给追问建议：excluded（连候选都进不去）更需要对症提问，
        # 否则用户只知道"判不出来"，不知道该补什么。
        if tier != "confirmed":
            miss_p = [e.text for e in primary_items if not e.satisfied]
            miss_s = [e.text for e in secondary_items if not e.satisfied]
            if m < min_p:
                need = min_p - m
                missing_for_confirm.append(
                    f"主症缺 {need} 项：{'、'.join(miss_p[:need]) or '（无可用项）'}"
                )
            if s < min_s:
                need = min_s - s
                missing_for_confirm.append(
                    f"次症缺 {need} 项：{'、'.join(miss_s[:need]) or '（无可用项）'}"
                )

        if t_ratio == 0 and any(not e.satisfied for e in tp_entries):
            notes.append("舌脉证据不足，本标准下判定以问诊为主")
        if unjudgeable:
            notes.append(
                "以下判据项无对应症状原子，未计分：" + "、".join(t for t in unjudgeable if t)
            )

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
            gate_relaxed=gate_relaxed,
        ))

    # 先按档位（confirmed > suspected > excluded）；档内「门槛正常的」优先于
    # 「靠放宽门槛进来的」，再按得分降序。
    tier_rank = {"confirmed": 0, "suspected": 1, "excluded": 2}
    out.sort(key=lambda c: (tier_rank[c.tier], c.gate_relaxed, -c.score))
    return out


def _missing_unique_to(a, b) -> list[str]:
    """只在 a 的判据里出现、且尚未满足、且有对应原子的项。

    问这些才有鉴别力：答"是"只会抬高 a 的分数，不会同时抬高 b。
    两者共有的项问再多也分不开。
    """
    keys_b = {(e.text or "").strip() for e in b.evidence}
    out: list[str] = []
    for e in a.evidence:
        text = (e.text or "").strip()
        if e.satisfied or not text or not e.matched_atoms:
            continue
        if e.kind not in ("primary", "secondary"):
            continue
        if text in keys_b:
            continue
        out.append(text)
    return out


def detect_composite(candidates: list[SyndromeCandidate]) -> list[CompositeHint]:
    """找出同时成立且分数接近的证型对。

    `tie` 表示两者分数完全相等 —— 判据重叠（如「脾胃湿热」与「虚类」共用纳呆/便溏）
    会造成这种局面，此时靠任何打分都分不出来，只能靠追问鉴别。
    旧实现只把名字写进 trace，下游拿不到、也没法据此追问。
    """
    confirmed = [c for c in candidates if c.tier == "confirmed"]
    out: list[CompositeHint] = []
    for i in range(len(confirmed)):
        for j in range(i + 1, len(confirmed)):
            a, b = confirmed[i], confirmed[j]
            gap = abs(a.score - b.score)
            if gap >= COMPOSITE_GAP:
                continue
            # 先问「挑战者」b 独有的项：答"是"才会把 b 抬过 a、翻转结论；
            # 先问 a 独有的项只会加固当前首推，对鉴别没有帮助。
            disc = _missing_unique_to(b, a) + _missing_unique_to(a, b)
            out.append(CompositeHint(
                primary_id=a.syndrome_id,
                primary_name=a.name,
                secondary_id=b.syndrome_id,
                secondary_name=b.name,
                gap=round(gap, 4),
                tie=gap <= 1e-9,
                discriminators=disc[:4],
            ))
    return out
