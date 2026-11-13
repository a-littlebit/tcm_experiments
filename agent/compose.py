"""双端文案生成。

结构与证据先就绪，这里只负责组织措辞。默认走模板，不依赖 LLM——
这是"断网可用"的落地点；接入 LLM 时替换本模块即可，其余不动。
"""

from __future__ import annotations

from .models import AdviceDocument, DiagnosisResult, FormulaRecommendation
from .store import Knowledge

DISCLAIMER = (
    "本结果由人工智能依据公开诊疗指南与中药标准生成，仅用于健康参考，"
    "不构成医学诊断或处方。用药须由执业中医师辨证后开具。"
)

# 证型的通俗解释（面向患者，避免术语堆叠）
SYNDROME_PLAIN = {
    "FD-01": "胃里有寒有热、寒热交织，气机堵在中间，所以既胀又怕凉、还觉得口干口苦。",
    "FD-02": "脾胃的「动力」不够，气又走不动，吃进去的东西运化不了，所以吃不下、容易累、大便偏稀。",
    "FD-03": "情绪不畅导致肝气郁结，横逆犯胃，胃气该降不降，所以两胁发胀、爱叹气、心烦。",
    "FD-04": "体内湿和热搅在一起，堵在中焦，所以胃脘痞闷、口苦口黏、大便不爽、小便偏黄。",
    "FD-05": "脾胃的「火候」不足，属于虚寒，得温得按会舒服些，受凉就加重。",
}

EVIDENCE_LABEL = {"primary": "主症", "secondary": "次症", "tongue": "舌象", "pulse": "脉象"}


def _hit_summary(result: DiagnosisResult, kb: Knowledge, limit: int = 12) -> str:
    if not result.hits:
        return "（无）"
    parts: list[str] = []
    for h in result.hits[:limit]:
        tag = {"text": "自述", "click": "点选", "tongue": "舌象", "pulse": "脉象"}[h.source]
        parts.append(f"{h.name}（{tag}）")
    more = "" if len(result.hits) <= limit else f" 等 {len(result.hits)} 项"
    return "、".join(parts) + more


def _lifestyle_lines(kb: Knowledge) -> list[str]:
    return [f"{item['text']}" for item in kb.syndromes.get("lifestyle", [])]


def patient_text(result: DiagnosisResult, kb: Knowledge) -> str:
    top = result.top
    lines: list[str] = []

    if top is None:
        lines.append("【初步判断】")
        lines.append(
            "你描述的情况还不足以对应本平台覆盖的证型。这可能是因为提供的症状较少，"
            "或症状不属于功能性消化不良的常见表现。"
        )
        lines.append("")
        lines.append("建议补充：胃脘部是否胀闷或疼痛、食欲与大便情况、是否怕凉或口干口苦。")
        lines.append("")
        lines.append("【生活调理】")
        for i, item in enumerate(_lifestyle_lines(kb), 1):
            lines.append(f"{i}. {item}")
        lines.append("")
        lines.append("【说明】")
        lines.append(DISCLAIMER)
        return "\n".join(lines)

    tier_word = "较符合" if top.tier == "confirmed" else "可能偏向"
    lines.append("【初步判断】")
    lines.append(f"根据你描述的情况，{tier_word}中医的「{top.name.replace('（弱）', '')}」。")
    plain = SYNDROME_PLAIN.get(top.syndrome_id)
    if plain:
        lines.append(f"通俗地说：{plain}")
    lines.append("")
    lines.append("【判断依据】")
    lines.append(f"你提到的：{_hit_summary(result, kb)}")
    lines.append("")

    if top.tier == "suspected" and top.missing_for_confirm:
        lines.append("【还需要了解】")
        for m in top.missing_for_confirm:
            lines.append(f"· {m}")
        lines.append("补充这些信息后，判断会更准确。")
        lines.append("")

    recs = [r for r in result.recommendations if not r.is_backup][:2]
    if recs:
        lines.append("【调理方向】")
        lines.append(f"中医思路是「{top.name.replace('（弱）', '')}」对应的治法，具体用药需由医师开具。")
        lines.append("以下为你可以在生活中配合的方向：")
    lines.append("")
    lines.append("【生活调理】")
    for i, item in enumerate(_lifestyle_lines(kb), 1):
        lines.append(f"{i}. {item}")
    lines.append("")

    if result.red_flags:
        lines.append("【需要尽快就医】")
        for f in result.red_flags:
            lines.append(f"· {f}")
        lines.append("")

    lines.append("【说明】")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def _formula_block(rec: FormulaRecommendation, kb: Knowledge, idx: int) -> list[str]:
    f = rec.formula
    lines: list[str] = []
    head = f"{idx}. {f.name}"
    tags: list[str] = []
    if f.evidence_level:
        tags.append(f"{f.evidence_level}证据")
    if f.strength:
        tags.append(f.strength)
    if f.applicability:
        tags.append(f"适用：{f.applicability}")
    if tags:
        head += f"（{'，'.join(tags)}）"
    if f.source_kind == "ancient":
        head += f"｜古籍同类方，出处：{f.local_source or '未标注'}"
    lines.append(head)
    if f.composition:
        lines.append(f"   组成：{'、'.join(f.composition)}")
    if f.modifications:
        mods = "；".join(
            f"{m['when']}加{'、'.join(m['add'])}" for m in f.modifications[:6]
        )
        lines.append(f"   加减：{mods}")
    if f.dosage:
        lines.append(f"   用法：{f.dosage}")
    if f.course:
        lines.append(f"   疗程：{f.course}")
    if f.safety_note:
        lines.append(f"   安全性：{f.safety_note}")
    if rec.safety.findings:
        for finding in rec.safety.findings:
            lines.append(f"   ⚠ {finding.category}：{finding.reason}")
    return lines


def clinician_text(result: DiagnosisResult, kb: Knowledge) -> str:
    lines: list[str] = []
    lines.append("【证型判定】")
    if not result.candidates:
        lines.append("无候选证型。")
    for c in result.candidates:
        mark = {"confirmed": "符合", "suspected": "证据不全", "excluded": "不符"}[c.tier]
        lines.append(
            f"· {c.name:<12} {mark:<6} 得分 {c.score:.2f}  "
            f"主症 {c.m}/2  次症 {c.s}/5  舌脉 {c.t_ratio:.2f}"
        )
    lines.append("")

    top = result.top
    if top:
        lines.append(f"【判据明细 · {top.name}】")
        for ev in top.evidence:
            label = EVIDENCE_LABEL.get(ev.kind, ev.kind)
            flag = "✓" if ev.satisfied else "✗"
            detail = ""
            if ev.satisfied_by:
                detail = f"（命中 {'、'.join(kb.atom(a)['name'] for a in ev.satisfied_by)}）"
            elif ev.missing:
                detail = f"（缺 {'、'.join(ev.missing)}）"
            lines.append(f"  {flag} {label}：{ev.text}{detail}")
        for note in top.notes:
            lines.append(f"  注：{note}")
        lines.append("")

    if result.red_flags:
        lines.append("【红旗症状】")
        for f in result.red_flags:
            lines.append(f"  ! {f}")
        lines.append("")

    if result.recommendations:
        lines.append("【推荐方剂】")
        primary = [r for r in result.recommendations if not r.is_backup]
        backup = [r for r in result.recommendations if r.is_backup]
        for i, rec in enumerate(primary, 1):
            lines.extend(_formula_block(rec, kb, i))
        if backup:
            lines.append("")
            lines.append("【备选方（首选方命中禁忌时启用）】")
            for i, rec in enumerate(backup, 1):
                lines.extend(_formula_block(rec, kb, i))
        lines.append("")

        skipped = [r for r in result.recommendations if r.disabled_reason]
        if skipped:
            lines.append("【已拦截】")
            for rec in skipped:
                lines.append(f"  × {rec.formula.name}：{rec.disabled_reason}")
            lines.append("")

    lines.append("【出处】")
    src = kb.syndromes["source"]
    lines.append(f"  {src['doc']}（{src['issuer']}），条款 {src['clauses']['syndrome_diagnosis']}、"
                 f"{src['clauses']['treatment']}、{src['clauses']['lifestyle']}")
    lines.append("  朱文锋. 中医常见证诊断标准. 湖南中医药大学学报, 2008（赋权方法学参考）")
    lines.append("")
    lines.append("【声明】")
    lines.append("  本系统为辅助决策工具，最终处方由医师判断。")
    return "\n".join(lines)


def compose(result: DiagnosisResult, kb: Knowledge) -> AdviceDocument:
    citations = [
        f"{kb.syndromes['source']['doc']} §{kb.syndromes['source']['clauses']['syndrome_diagnosis']}",
        f"{kb.syndromes['source']['doc']} §{kb.syndromes['source']['clauses']['treatment']}",
        f"{kb.syndromes['source']['doc']} §{kb.syndromes['source']['clauses']['lifestyle']}",
        "GB/T 40665.1-2021 §5.2.13（舌象四轴）",
        "GB/T 16751.2-2021（证候命名）",
    ]
    return AdviceDocument(
        patient_text=patient_text(result, kb),
        clinician_text=clinician_text(result, kb),
        citations=citations,
        disclaimer=DISCLAIMER,
    )
