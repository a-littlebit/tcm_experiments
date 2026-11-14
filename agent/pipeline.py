"""编排层：把各 stage 串成一次完整推理。

依赖在此注入（Knowledge、Corpus），下游模块保持纯函数。
"""

from __future__ import annotations

from .compose import compose
from .rewrite import make_rewriter
from .diagnose import detect_composite, diagnose
from .models import (
    AblationConfig,
    DiagnosisResult,
    FormulaCandidate,
    FormulaRecommendation,
    PatientProfile,
)
from .normalize import normalize
from .rerank import build_query, guideline_formulas, rank_ancient
from .retrieve import Corpus
from .safety import check_formula, check_red_flags
from .store import Knowledge, load_knowledge

_KB: Knowledge | None = None
_CORPUS: Corpus | None = None


def _resources() -> tuple[Knowledge, Corpus]:
    global _KB, _CORPUS
    if _KB is None:
        _KB = load_knowledge()
    if _CORPUS is None:
        _CORPUS = Corpus()
    return _KB, _CORPUS


def _evaluate_formulas(
    syndrome_id: str,
    syndrome_name: str,
    active_atoms: set[str],
    profile: PatientProfile,
    kb: Knowledge,
    raw_text: str = "",
) -> tuple[list[FormulaRecommendation], list[FormulaRecommendation]]:
    """返回 (首选, 备选)。block 的方直接进备选的 disabled 位。"""
    primary: list[FormulaRecommendation] = []
    backup: list[FormulaRecommendation] = []
    blocked: list[FormulaRecommendation] = []

    for f in guideline_formulas(syndrome_id, kb):
        report = check_formula(
            f, kb, profile=profile,
            active_atoms=active_atoms,
            syndrome_id=syndrome_id,
            syndrome_name=syndrome_name,
            raw_text=raw_text,
        )
        rec = FormulaRecommendation(formula=f, safety=report)
        if report.action == "block":
            rec.disabled_reason = "；".join(
                f"{x.category}：{x.reason}" for x in report.blocks
            ) or "命中禁忌"
            blocked.append(rec)
        elif report.action == "downgrade":
            rec.is_backup = True
            backup.append(rec)
        else:
            primary.append(rec)

    # 首选方按证据等级排序后取第一个；其余同列备选
    if primary:
        head = primary[0]
        for rest in primary[1:]:
            rest.is_backup = True
            backup.append(rest)
        primary = [head]

    return primary, backup + blocked


def run(
    text: str = "",
    clicked: list[str] | None = None,
    modality: list[dict] | None = None,
    profile: PatientProfile | None = None,
    top_k_ancient: int = 2,
    kb: Knowledge | None = None,
    corpus: Corpus | None = None,
    ablation: AblationConfig | None = None,
    use_llm: bool = False,
    llm_cfg=None,
    rewrite_targets: tuple[str, ...] = ("patient",),
    backend: str = "json",
) -> DiagnosisResult:
    """backend="graph" 时改用图谱知识源，算法链路完全不变。

    默认 "json"；图谱不可达 / 缺凭据时由 GraphKnowledge 构造过程明确抛错，
    不静默回退到 JSON 后端。
    """
    if backend not in ("json", "graph"):
        raise ValueError(f"未知 backend: {backend}，可选 json / graph")
    if backend == "graph":
        from .graph_kb import GraphKnowledge, GraphCorpus
        kb, corpus = GraphKnowledge(), GraphCorpus()
    else:
        kb = kb or _resources()[0]
        corpus = corpus or _resources()[1]
    profile = profile or PatientProfile()
    ablation = ablation or AblationConfig()
    result = DiagnosisResult()
    rewriter = make_rewriter(kb, llm_cfg) if use_llm else None
    if use_llm:
        result.trace.append(
            f"已启用 LLM 改写（目标：{'、'.join(rewrite_targets)}；循证段落固定）"
        )

    # 1. 红旗症状 —— 优先级高于一切
    alerts, interrupt = check_red_flags(text or "", kb, profile)
    result.red_flags = alerts
    if interrupt:
        result.halted = True
        result.trace.append("命中红旗症状，流程中断，不进入辨证与选方")
        result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
        return result

    # 2. 归一
    hits = normalize(text=text or "", clicked=clicked, modality=modality, kb=kb)
    if ablation.no_multimodal:
        hits = [h for h in hits if h.source in ("text", "click")]
        result.trace.append("消融：已丢弃多模态证据")
    result.hits = hits
    result.trace.append(f"归一得到 {len(hits)} 个症状")

    if not hits:
        result.trace.append("无可用症状，返回空结果")
        result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
        return result

    # 3. 辨证
    candidates = diagnose(hits, kb, strict_groups=ablation.strict_groups)
    if ablation.no_gating:
        candidates.sort(key=lambda c: -c.score)
        result.trace.append("消融：排序忽略档位门控")
    result.candidates = candidates
    top = result.top
    if top is None:
        result.trace.append("5 个证型均不满足判据，不出方")
        result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
        return result

    composites = detect_composite(candidates)
    if composites:
        result.trace.extend(f"可能为复合证：{a} 兼 {b}" for a, b in composites)
    result.trace.append(f"首推证型：{top.name}（{top.tier}，得分 {top.score:.2f}）")

    # 4. 选方 + 安全校验
    active = {h.atom_id for h in hits}
    primary, backup = _evaluate_formulas(
        top.syndrome_id, top.name, active, profile, kb, raw_text=text or ""
    )
    result.recommendations = primary + backup

    if primary:
        result.trace.append(f"首选方：{primary[0].formula.name}")
    elif backup:
        usable = [r for r in backup if not r.disabled_reason]
        if usable:
            result.trace.append("首选方全部命中禁忌，启用备选方")
        else:
            result.trace.append("全部推荐方命中禁忌，不出方")

    # 5. 古籍同类方（佐证链）
    if top.tier in ("confirmed", "suspected") and not ablation.no_ancient:
        if corpus.available:
            exclude = {r.formula.name for r in result.recommendations}
            query = build_query(top, hits, kb)
            ancient = rank_ancient(
                query, top, kb, corpus, exclude, top_k=top_k_ancient,
                trace=result.trace,
            )
            for a in ancient:
                report = check_formula(
                    a, kb, profile=profile, active_atoms=active,
                    syndrome_id=top.syndrome_id, syndrome_name=top.name,
                    raw_text=text or "",
                )
                rec = FormulaRecommendation(formula=a, safety=report, is_backup=True)
                if report.action == "block":
                    rec.disabled_reason = "；".join(
                        f"{x.category}：{x.reason}" for x in report.blocks
                    )
                result.recommendations.append(rec)
            result.trace.append(f"古籍同类方 {len(ancient)} 首")
        else:
            result.trace.append("古籍语料不可用（未构建 .cache/corpus.jsonl）")

    # 6. 生成
    result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
    if result.advice.degraded:
        result.trace.extend(result.advice.degraded)
    return result
