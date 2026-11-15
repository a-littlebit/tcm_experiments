"""安全校验。

四道检查按 check_order 执行：红旗 → 人口学 → 配伍禁忌 → 毒性 → 症状/证型禁忌。
命中即产出 finding；最终 action 决定是照常输出、切备选方，还是不出方。
本模块为纯函数，不做 I/O，不依赖 LLM。
"""

from __future__ import annotations

from .models import FormulaCandidate, PatientProfile, SafetyFinding, SafetyReport
from .store import Knowledge

# 人口学关键词，用于既往史/状态的模糊匹配
_DEMO_KEYS = {
    "妊娠": "pregnant",
    "怀孕": "pregnant",
    "孕妇": "pregnant",
    "哺乳": "lactating",
    "喂奶": "lactating",
    "月经": "menstruating",
    "经期": "menstruating",
}


def _canon_set(kb: Knowledge, names: list[str]) -> set[str]:
    out: set[str] = set()
    for n in names:
        c = kb.canonical_herb(n)
        out.add(c or n)
    return out


def _composition_canon(kb: Knowledge, formula: FormulaCandidate) -> dict[str, str]:
    """组成药 -> 规范名。保留原文以便在提示中显示用户看到的写法。"""
    return {h: (kb.canonical_herb(h) or h) for h in formula.composition}


def _check_pairs(
    kb: Knowledge,
    formula: FormulaCandidate,
    comp: dict[str, str],
    section: str,
    category: str,
    level: str,
) -> list[SafetyFinding]:
    findings: list[SafetyFinding] = []
    data = kb.safety[section]
    pairs = list(data.get("pairs", [])) + list(data.get("extended_pairs", []))
    present: dict[str, str] = {}
    for raw, canon in comp.items():
        present.setdefault(canon, raw)

    for pair in pairs:
        side_a = _canon_set(kb, pair["a"]) & set(present)
        side_b = _canon_set(kb, pair["b"]) & set(present)
        if side_a and side_b:
            a_raw = present[sorted(side_a)[0]]
            b_raw = present[sorted(side_b)[0]]
            findings.append(SafetyFinding(
                rule_id=pair["id"],
                level=level,  # type: ignore[arg-type]
                category=category,
                herb=f"{a_raw}+{b_raw}",
                reason=pair.get("note") or f"{a_raw} 与 {b_raw} 属{category}，禁止同方使用",
                source=data.get("rule_text", ""),
            ))
    return findings


def _herbs_in(kb: Knowledge, formula: FormulaCandidate, names: list[str]) -> list[str]:
    """返回方中命中的禁忌药（用方剂里的原始写法）。"""
    targets = _canon_set(kb, names)
    return [h for h in formula.composition if (kb.canonical_herb(h) or h) in targets]


def _check_profile(
    kb: Knowledge, formula: FormulaCandidate, profile: PatientProfile
) -> list[SafetyFinding]:
    """妊娠检查。妊娠有独立的禁用/慎用清单，优先于症状表里的 TB-11。"""
    findings: list[SafetyFinding] = []
    preg = kb.safety["pregnancy"]

    if not profile.pregnant:
        return findings

    hit = _herbs_in(kb, formula, preg["forbidden"]["herbs"])
    if hit:
        findings.append(SafetyFinding(
            rule_id="PREG-FORBID",
            level="block",
            category="妊娠禁忌",
            herb="、".join(hit),
            reason=f"妊娠禁用：{'、'.join(hit)}",
            source="safety_rules.pregnancy.forbidden",
        ))
    hit2 = _herbs_in(kb, formula, preg["caution"]["herbs"])
    if hit2:
        findings.append(SafetyFinding(
            rule_id="PREG-CAUTION",
            level="downgrade",
            category="妊娠慎用",
            herb="、".join(hit2),
            reason=f"妊娠慎用：{'、'.join(hit2)}，需医师权衡",
            source="safety_rules.pregnancy.caution",
        ))
    return findings


def _triggered(rule: dict, profile: PatientProfile, active_atoms: set[str],
               syndrome_id: str, syndrome_name: str, raw_text: str) -> bool:
    ttype = rule["trigger_type"]
    blob = " ".join(profile.conditions) + " " + raw_text

    if ttype == "symptom":
        if set(rule.get("l1_ids") or []) & active_atoms:
            return True
        # L1 无法覆盖的状态（如月经过多）可由既往史/文本直接触发
        return any(k in blob for k in rule["normalized"])
    if ttype == "syndrome":
        if syndrome_id and syndrome_id in (rule.get("syndrome_ids") or []):
            return True
        return any(k in syndrome_name for k in rule["raw_symptoms"])
    if ttype == "demographic":
        for key in rule["normalized"]:
            for kw, attr in _DEMO_KEYS.items():
                # 部分匹配：»哺乳期« 应命中 »哺乳«，»月经期« 应命中 »月经«
                if (kw in key or key in kw) and getattr(profile, attr):
                    return True
        return False
    if ttype == "history":
        return any(k in blob for k in rule["normalized"])
    return False


def _check_toxicity(kb: Knowledge, formula: FormulaCandidate) -> list[SafetyFinding]:
    """毒性处理口径。

    有毒/小毒不构成「不可用」——指南强推荐的半夏泻心汤本身就含半夏，
    把它降级会与指南自相矛盾。正确做法是标注炮制与煎法要求，并约束剂量输出
    （患者端一律不出剂量，由 compose 控制）。只有大毒（level 3）才拦截。
    """
    findings: list[SafetyFinding] = []
    special = kb.safety["toxicity_policy"]["special_processing"]
    for herb in formula.composition:
        rec = kb.resolve_herb(herb)
        if not rec or not rec.get("is_toxic"):
            continue
        level = int(rec.get("toxicity_level", 0))
        canon = rec["name"]
        labels = "、".join(rec.get("toxicity_labels") or []) or "未标注"
        base = f"{herb}（{canon}）毒性等级 {level}（{labels}）"
        reason = f"{base}。{special[canon]}" if canon in special else f"{base}，需按规范炮制并按医嘱使用"

        if level >= 3:
            findings.append(SafetyFinding(
                rule_id="TOX-L3",
                level="block",
                category="大毒药材",
                herb=herb,
                reason=f"{reason}｜属大毒，一律不出方",
                source="herb_properties",
            ))
        else:
            findings.append(SafetyFinding(
                rule_id=f"TOX-L{level}",
                level="warn",
                category="毒性药材",
                herb=herb,
                reason=reason,
                source="herb_properties",
            ))
    return findings


def _check_symptom_taboo(
    kb: Knowledge,
    formula: FormulaCandidate,
    profile: PatientProfile,
    active_atoms: set[str],
    syndrome_id: str,
    syndrome_name: str,
    raw_text: str = "",
) -> list[SafetyFinding]:
    # TB-11（妊娠）由 pregnancy 的独立禁用/慎用清单取代，跳过以免同一禁忌重复报告
    superseded = {"TB-11"}
    findings: list[SafetyFinding] = []
    for rule in kb.safety["symptom_taboo"]["rules"]:
        if rule["id"] in superseded:
            continue
        if not _triggered(rule, profile, active_atoms, syndrome_id, syndrome_name, raw_text):
            continue
        hit = _herbs_in(kb, formula, rule["herbs"])
        if not hit:
            continue
        findings.append(SafetyFinding(
            rule_id=rule["id"],
            level="downgrade",
            category=f"禁忌（{rule['trigger_type']}）",
            herb="、".join(hit),
            reason=f"{'/'.join(rule['normalized'])}情况下不宜使用：{'、'.join(hit)}。{rule.get('rationale','')}",
            source="safety_rules.symptom_taboo",
        ))
    return findings


def _hit_outside_except(text: str, key: str, excepts: list[str]) -> bool:
    """关键词命中，且该次出现不落在任何排除短语内。

    红旗是纯子串匹配，`发热` 会命中「手心发热」「五心烦热」——那是阴虚内热的
    典型表述，不是感染性发热，误判会直接把患者踢出辨证流程。
    排除短语写在 KB 的 `except` 字段里，保持"知识归知识、代码归代码"。
    """
    start = 0
    while True:
        i = text.find(key, start)
        if i < 0:
            return False
        start = i + 1
        covered = False
        for e in excepts:
            j = text.find(e)
            while j >= 0:
                if j <= i and i + len(key) <= j + len(e):
                    covered = True
                    break
                j = text.find(e, j + 1)
            if covered:
                break
        if not covered:
            return True


def check_red_flags(
    raw_text: str,
    kb: Knowledge,
    profile: PatientProfile | None = None,
) -> tuple[list[str], bool]:
    """红旗症状检查。返回 (提示列表, 是否必须中断辨证)。

    中断优先级高于一切：命中即不再进入证型推断与选方。
    """
    profile = profile or PatientProfile()
    alerts: list[str] = []
    interrupt = False

    for rf in kb.syndromes.get("red_flags", []):
        excepts = rf.get("except") or []
        hit = [k for k in rf.get("keywords") or []
               if _hit_outside_except(raw_text, k, excepts)]
        if hit:
            alerts.append(f"{rf['text']}（命中：{'、'.join(hit)}）→ {rf['action']}")
            if rf.get("interrupt", True):
                interrupt = True
        elif rf["id"] == "RF-06" and profile.age and profile.age > 40:
            alerts.append(f"{rf['text']} → {rf['action']}")
    return alerts, interrupt


def check_formula(
    formula: FormulaCandidate,
    kb: Knowledge,
    profile: PatientProfile | None = None,
    active_atoms: set[str] | None = None,
    syndrome_id: str = "",
    syndrome_name: str = "",
    raw_text: str = "",
) -> SafetyReport:
    profile = profile or PatientProfile()
    active_atoms = active_atoms or set()
    comp = _composition_canon(kb, formula)

    findings: list[SafetyFinding] = []
    findings += _check_pairs(kb, formula, comp, "incompatibility_18", "十八反", "block")
    findings += _check_pairs(kb, formula, comp, "antagonism_19", "十九畏", "block")
    findings += _check_profile(kb, formula, profile)
    findings += _check_toxicity(kb, formula)
    findings += _check_symptom_taboo(
        kb, formula, profile, active_atoms, syndrome_id, syndrome_name, raw_text
    )

    if any(f.level == "block" for f in findings):
        action = "block"
    elif any(f.level == "downgrade" for f in findings):
        action = "downgrade"
    else:
        action = "ok"

    notes: list[str] = []
    if action == "block":
        notes.append("命中绝对禁忌，本方不予输出")
    elif action == "downgrade":
        notes.append("存在条件性禁忌，降级为备选方或需医师确认")
    warns = [f for f in findings if f.level == "warn"]
    if warns:
        notes.append(f"含需注意事项 {len(warns)} 项，详见 findings")

    return SafetyReport(action=action, findings=findings, notes=notes)
