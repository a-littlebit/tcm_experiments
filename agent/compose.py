"""双端文案生成。

结构分成两段：

- **可改写段**（intro / body）：证型解释、依据、方剂清单。措辞可交给 LLM。
- **固定段**（tail）：生活调养（指南第 8 章原文）、就医提示、出处、免责声明。
  这一段**永不交给模型改写**——它是循证内容，任何措辞漂移都是合规风险。

默认不调用 LLM；传入 rewriter 时只替换可改写段。
"""

from __future__ import annotations

from typing import Callable

from .models import AdviceDocument, DiagnosisResult, FormulaRecommendation
from .store import Knowledge

DISCLAIMER = (
    "本结果由人工智能依据公开诊疗指南与中药标准生成，仅用于健康参考，"
    "不构成医学诊断或处方，不能替代专业医师的诊断。"
    "用药须由执业中医师辨证后开具。"
)

# 证型的通俗解释（面向患者，避免术语堆叠）
SYNDROME_PLAIN = {
    "S-01": "胃里有寒有热、寒热交织，气机堵在中间，所以既胀又怕凉、还觉得口干口苦。",
    "S-02": "脾胃的「动力」不够，气又走不动，吃进去的东西运化不了，所以吃不下、容易累、大便偏稀。",
    "S-03": "情绪不畅导致肝气郁结，横逆犯胃，胃气该降不降，所以两胁发胀、爱叹气、心烦。",
    "S-04": "体内湿和热搅在一起，堵在中焦，所以胃脘痞闷、口苦口黏、身上发沉、大便黏滞。",
    "S-05": "脾胃的「火候」不足，属于虚寒，得温得按会舒服些，受凉就加重。",
    "S-06": "肝气郁久了化成热，热灼胃腑，所以胃里灼痛、反酸口苦、人容易急躁。",
    "S-07": "脾胃运化无力，吃点东西就胀、饭后更明显，人也总是提不起劲。",
    "S-08": "胃里的津液不足，像锅里水少了烧得发干，所以灼热隐痛、口干、饿却不想吃。",
    "S-09": "病久血行不畅、瘀在胃络，所以痛处固定、像针扎一样。",
}

EVIDENCE_LABEL = {"primary": "主症", "secondary": "次症", "tongue": "舌象", "pulse": "脉象"}

Rewriter = Callable[[str, str], str]
"""rewriter(text, audience) -> 改写后的文本。audience ∈ {"patient", "clinician"}"""


# --------------------------------------------------------------------------
# 公共片段
# --------------------------------------------------------------------------
def _hit_summary(result: DiagnosisResult, limit: int = 12) -> str:
    if not result.hits:
        return "（无）"
    parts: list[str] = []
    for h in result.hits[:limit]:
        tag = {"text": "自述", "click": "点选", "tongue": "舌象", "pulse": "脉象"}[h.source]
        parts.append(f"{h.name}（{tag}）")
    more = "" if len(result.hits) <= limit else f" 等 {len(result.hits)} 项"
    return "、".join(parts) + more


def _formula_block(rec: FormulaRecommendation, idx: int) -> list[str]:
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
    if f.rank_reason:
        lines.append("   佐证依据：" + "；".join(f.rank_reason))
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
    for finding in rec.safety.findings:
        lines.append(f"   ⚠ {finding.category}：{finding.reason}")
    return lines


# --------------------------------------------------------------------------
# 患者端
# --------------------------------------------------------------------------
def patient_intro(result: DiagnosisResult) -> str:
    """可交给 LLM 改写的部分。"""
    top = result.top
    lines: list[str] = []

    # 红旗中断必须排在所有分支之前：命中红旗时 top 恒为 None，
    # 若落到下面的「症状较少、建议补充」分支，就会出现自相矛盾的两段话
    # （一边说"尽快就医、中断辨证"，一边说"再补充几点"）。
    if result.halted:
        lines.append("【需要优先处理】")
        lines.append(
            "你描述的情况里有需要优先排查的信号，这类情况不适合按常见证型自行调理，"
            "所以这里不做辨证。"
        )
        lines.append("请尽快到消化内科就诊；如果症状较重或突然加重，请直接去急诊。")
        lines.append("具体原因见下方【需要尽快就医】。")
        return "\n".join(lines)

    if result.insufficient:
        lines.append("【初步判断】")
        lines.append(
            "你描述的情况里，能明确认定的症状还比较少，暂时不足以下结论。"
            "（信息不够时硬给一个判断，反而容易指错方向。）"
        )
        if result.followup:
            lines.append("")
            lines.append("【还需要了解】")
            for q in result.followup:
                lines.append(f"· {q}")
            lines.append("补充这几点之后，判断会清楚很多。")
        return "\n".join(lines)

    if top is None:
        lines.append("【初步判断】")
        lines.append(
            "你描述的情况还不足以对应本平台覆盖的证型。这可能是因为提供的症状较少，"
            "或症状不属于功能性消化不良的常见表现。"
        )
        lines.append("建议补充：胃脘部是否胀闷或疼痛、食欲与大便情况、是否怕凉或口干口苦。")
        return "\n".join(lines)

    tier_word = "较符合" if top.tier == "confirmed" else "可能偏向"
    lines.append("【初步判断】")
    lines.append(f"根据你描述的情况，{tier_word}中医的「{top.name.replace('（弱）', '')}」。")
    plain = SYNDROME_PLAIN.get(top.syndrome_id)
    if plain:
        lines.append(f"通俗地说：{plain}")
    lines.append("")
    lines.append("【判断依据】")
    lines.append(f"你提到的：{_hit_summary(result)}")

    if result.confirm_hints:
        # weakest 追问是软提示：出方照常，只是把"某条证据待确认"告诉患者。
        lines.append("")
        lines.append("【建议确认】")
        for h in result.confirm_hints:
            lines.append(f"· {h.question}")
        lines.append("这一条如果与实际情况不符，请告诉医师，结论可能需要调整。")

    if result.composites:
        lines.append("")
        lines.append("【兼证提示】")
        for c in result.composites:
            if c.tie:
                lines.append(
                    f"· 「{c.primary_name}」与「{c.secondary_name}」的判据同时成立，"
                    f"现有描述分不出主次，下面先按前者给方向。"
                )
            else:
                lines.append(f"· 可能兼见「{c.secondary_name}」，与主证得分接近。")
        if result.discrimination:
            lines.append("")
            lines.append("【需要区分】")
            for q in result.discrimination:
                lines.append(f"· {q}")
            lines.append("补充这几点，才能分清上面两个证型。")

    if top.tier == "suspected" and top.missing_for_confirm:
        lines.append("")
        lines.append("【还需要了解】")
        for m in top.missing_for_confirm:
            lines.append(f"· {m}")
        lines.append("补充这些信息后，判断会更准确。")

    if result.semantic_formulas:
        # 患者端不列方名：方名是可执行信息，一旦出现就可能被自行抓药。
        # 但仍让患者知道"另有方向相反的记载已被排除"——这是他能自行判断的线索。
        lines.append("")
        lines.append("【典籍参考】")
        lines.append(
            f"另检索典籍记载中与你的描述方向相近的方剂 {len(result.semantic_formulas)} 首，"
            "已交予医师参考；方向相反的记载已排除，不作为你的依据。"
        )

    if any(not r.is_backup for r in result.recommendations):
        lines.append("")
        lines.append("【调理方向】")
        lines.append("中医思路是围绕上面这个证型来调（具体用药需由医师开具），"
                     "以下是你可以在生活中配合的方向。")
    return "\n".join(lines)


def patient_tail(result: DiagnosisResult, kb: Knowledge) -> str:
    """固定段：指南原文 + 就医提示 + 免责，永不交给模型。"""
    # 红旗中断时不谈生活调理：此时结论是"先去排查"，给一堆日常建议会稀释重点，
    # 也容易被误读成"问题不大，调理一下就行"。
    lines: list[str] = []
    if not result.halted:
        lines += ["", "【生活调理】"]
        if result.health_advice:
            # 已过治法锚定与药名检查：针对本次证型，而不是所有患者共用的 4 条。
            # 生成失败或校验不足时 health_advice 为空，自动回退模板。
            for i, item in enumerate(result.health_advice, 1):
                lines.append(f"{i}. {item.text}")
        else:
            for i, item in enumerate(kb.syndromes.get("lifestyle", []), 1):
                lines.append(f"{i}. {item['text']}")
    if result.red_flags:
        lines.append("")
        lines.append("【需要尽快就医】")
        for f in result.red_flags:
            lines.append(f"· {f}")
    lines.append("")
    lines.append("【说明】")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 医生端
# --------------------------------------------------------------------------
def clinician_body(result: DiagnosisResult, kb: Knowledge) -> str:
    lines: list[str] = ["【证型判定】"]
    if not result.candidates:
        lines.append("无候选证型。")
    for c in result.candidates:
        mark = {"confirmed": "符合", "suspected": "证据不全", "excluded": "不符"}[c.tier]
        lines.append(
            f"· {c.name:<12} {mark:<6} 得分 {c.score:.2f}  "
            f"主症 {c.m}/2  次症 {c.s}/5  舌脉 {c.t_ratio:.2f}"
        )

    top = result.top
    if top:
        lines.append("")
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

    if result.red_flags:
        lines.append("")
        lines.append("【红旗症状】")
        for f in result.red_flags:
            lines.append(f"  ! {f}")

    if result.composites:
        lines.append("")
        lines.append("【兼证】")
        for c in result.composites:
            if c.tie:
                lines.append(
                    f"  · {c.primary_name} 与 {c.secondary_name} 判据同时成立且得分持平，"
                    f"现有证据无法区分"
                )
            else:
                lines.append(
                    f"  · 疑兼 {c.secondary_name}（与 {c.primary_name} 分差 {c.gap:.2f}）"
                )
        if result.discrimination:
            lines.append("  鉴别要点（任一项成立即偏向对应证型）：")
            for q in result.discrimination:
                lines.append(f"    - {q}")

    if result.recommendations:
        lines.append("")
        lines.append("【推荐方剂】")
        primary = [r for r in result.recommendations if not r.is_backup]
        backup = [r for r in result.recommendations if r.is_backup]
        for i, rec in enumerate(primary, 1):
            lines.extend(_formula_block(rec, i))
        if backup:
            lines.append("")
            lines.append("【备选方（首选方命中禁忌时启用）】")
            for i, rec in enumerate(backup, 1):
                lines.extend(_formula_block(rec, i))

        skipped = [r for r in result.recommendations if r.disabled_reason]
        if skipped:
            lines.append("")
            lines.append("【已拦截】")
            for rec in skipped:
                lines.append(f"  × {rec.formula.name}：{rec.disabled_reason}")

    if result.semantic_formulas:
        lines.append("")
        lines.append("【语义佐证（患者描述→功效段召回，未纳入证型映射）】")
        for rec in result.semantic_formulas:
            f = rec.formula
            basis = next((x.replace("依据 ", "") for x in f.rank_reason
                          if x.startswith("依据 ")), "")
            grade = "高度吻合" if any(
                v.relevance == "strong_match" and v.name == f.name
                for v in result.verdicts) else "方向一致"
            lines.append(f"  · {f.name}｜{grade}｜{f.local_source or '未标注'}"
                         f"｜依据 {basis or '—'}")
        lines.append("  注：本块未经证型映射验证，仅供医师复核；"
                     "「高度吻合」表示原话症状与功效段有具体对应。")

    opposite = [v for v in result.verdicts if v.relevance == "opposite"]
    if opposite:
        lines.append("")
        lines.append("【方向相反（已排除）】")
        for v in opposite[:5]:
            lines.append(f"  · {v.name}｜依据 {v.basis or '—'}")

    hinted = [v for v in result.verdicts if v.syndrome_hint and v.syndrome_hint_tier]
    if hinted:
        lines.append("")
        lines.append("【另一可能方向（供参考，未纳入首推）】")
        for v in hinted[:3]:
            name = next((c.name for c in result.candidates
                         if c.syndrome_id == v.syndrome_hint), v.syndrome_hint)
            lines.append(f"  · {name}（{v.syndrome_hint_tier}）"
                         f"← 由《{v.name}》的方向推得，判据已复核")

    if result.confirm_hints:
        lines.append("")
        lines.append("【待确认证据（判定层 weakest）】")
        for h in result.confirm_hints:
            lines.append(f"  · {h.atom}｜上游置信度 {h.confidence:.2f}"
                         f"（{h.match or '—'}）｜{h.question}")
        lines.append("  注：置信度是命中方式分级，不是临床确凿度；"
                     "本块不拦截出方，仅供复核。")

    if result.health_advice:
        # 让医师看到患者端实际收到的内容，并明确它的校验边界：
        # 只过了药名与治法方向，人群（妊娠/哺乳/基础病）没有程序化校验。
        lines.append("")
        lines.append("【生活调理（患者端同步）】")
        for i, item in enumerate(result.health_advice, 1):
            lines.append(f"  {i}. {item.text}（{item.basis}）")
        lines.append("  注：本组建议由模型按证型治法生成，仅做过药名与治法方向校验，"
                     "未按妊娠、哺乳、基础病等人群因素做安全校验，请医师自行把关。")
    return "\n".join(lines)


def _doc_refs(kb: Knowledge, result: DiagnosisResult | None) -> list[tuple[dict, dict]]:
    """返回本次判定实际用到的 (证型来源, 文档) 对，保持确定性顺序。"""
    docs = kb.syndromes.get("documents") or {}
    top = result.top if result else None
    pairs: list[tuple[dict, dict]] = []
    if top and top.sources:
        for s in top.sources:
            doc = docs.get(s["doc"])
            if doc:
                pairs.append((s, doc))
    if not pairs:
        pairs = [({}, d) for d in docs.values()]
    return pairs


def clinician_tail(kb: Knowledge, result: DiagnosisResult | None = None) -> str:
    lines: list[str] = ["", "【判据来源】"]
    for src, doc in _doc_refs(kb, result):
        lines.append(f"  {doc.get('title', '')}（{doc.get('issuer', '')}）")
        if src.get("syndrome_clause"):
            lines.append(
                f"    本证型 §{src['syndrome_clause']}，治法与方剂 "
                f"§{src.get('treatment_clause') or '—'}"
            )
        clauses = doc.get("clauses") or {}
        if clauses:
            lines.append(
                f"    诊断标准 §{clauses.get('syndrome_diagnosis', '—')}，"
                f"生活指导 §{clauses.get('lifestyle', '—')}"
            )
    lines.append("  朱文锋. 中医常见证诊断标准. 湖南中医药大学学报, 2008（赋权方法学参考）")
    lines.append("")
    lines.append("【声明】")
    lines.append("  本系统为辅助决策工具，最终处方由医师判断。")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def patient_text(result: DiagnosisResult, kb: Knowledge) -> str:
    return patient_intro(result) + "\n" + patient_tail(result, kb)


def clinician_text(result: DiagnosisResult, kb: Knowledge) -> str:
    return clinician_body(result, kb) + "\n" + clinician_tail(kb, result)


def compose(
    result: DiagnosisResult,
    kb: Knowledge,
    rewriter: Rewriter | None = None,
    rewrite_targets: tuple[str, ...] = ("patient",),
) -> AdviceDocument:
    """rewriter 为 None 时走纯模板（断网可用）。

    `rewrite_targets` 默认只改患者端：医生端是结构化记录，改写收益低而 token 成本高
    （实测医生端占一次诊疗 LLM 用量的 ~80%）。需要时传 ("patient", "clinician")。
    """
    degraded: list[str] = []

    if rewriter is None:
        p_text = patient_text(result, kb)
        c_text = clinician_text(result, kb)
    else:
        # 两个受众分别降级：一端失败不应连累另一端
        p_text = patient_text(result, kb)
        c_text = clinician_text(result, kb)

        if "patient" in rewrite_targets:
            try:
                p_rewritten = rewriter(patient_intro(result), "patient")
                p_text = p_rewritten + "\n" + patient_tail(result, kb)
            except Exception as e:
                degraded.append(f"患者端改写失败，已退回模板：{type(e).__name__}: {e}")

        if "clinician" in rewrite_targets:
            try:
                c_rewritten = rewriter(clinician_body(result, kb), "clinician")
                c_text = c_rewritten + "\n" + clinician_tail(kb, result)
            except Exception as e:
                degraded.append(f"医生端改写失败，已退回模板：{type(e).__name__}: {e}")

    citations: list[str] = []
    for src, doc in _doc_refs(kb, result):
        parts = [f"{doc.get('title', '')}"]
        if src.get("syndrome_clause"):
            parts.append(f"§{src['syndrome_clause']}")
            if src.get("treatment_clause"):
                parts.append(f"§{src['treatment_clause']}")
        clauses = doc.get("clauses") or {}
        if clauses.get("lifestyle"):
            parts.append(f"§{clauses['lifestyle']}")
        citations.append(" ".join(parts))
    citations += [
        "GB/T 40665.1-2021 §5.2.13（舌象四轴）",
        "GB/T 16751.2-2021（证候命名）",
    ]
    return AdviceDocument(
        patient_text=p_text,
        clinician_text=c_text,
        citations=citations,
        disclaimer=DISCLAIMER,
        degraded=degraded,
    )
