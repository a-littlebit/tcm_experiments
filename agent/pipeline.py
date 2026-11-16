"""编排层：把各 stage 串成一次完整推理。

依赖在此注入（Knowledge、Corpus），下游模块保持纯函数。
"""

from __future__ import annotations

from .ancient_semantic import recall
from .compose import compose
from .rewrite import make_rewriter
from .diagnose import detect_composite, diagnose
from .fusion import adjudicate_hint, advise, judge
from .models import (
    AblationConfig,
    ConfirmHint,
    DiagnosisResult,
    FormulaCandidate,
    FormulaRecommendation,
    PatientProfile,
)
from .normalize import merge, normalize
from .rerank import build_query, guideline_formulas, rank_ancient
from .retrieve import Corpus
from .safety import check_formula, check_red_flags
from .store import Knowledge, load_knowledge

_KB: Knowledge | None = None
_CORPUS: Corpus | None = None

# 出方所需的最少「确证原子」数（confidence ≥ 0.85）。
# 含义：至少 N 条独立症状是患者明确说出/点选/客观检出、或由高精度规则命中的。
# 模糊命中不算数（见 models.SymptomHit.is_confirmed）。
MIN_CONFIRMED_ATOMS = 3
# suspected 档出方的补充条件：要么有次症（s≥1），要么主症足够多（m≥3）。
# 只放宽一项 —— 指南是 2/2，这里不允许"2 主症 + 0 次症"就开方。
SUSPECTED_MIN_S = 1
SUSPECTED_STRONG_M = 3
# 是否允许 suspected 档出方。False = 只有判据满足（confirmed）才出方。
ALLOW_SUSPECTED = True

# 最终融合：一次送多少候选给判定、最多落地多少首语义方。
# 上限是实测逼出来的：首跑时 30 首里 20 首被判 match 并全部落地，
# 医生端一下出现 20 首佐证 —— 判定对"给了候选就挑几首"有明显殷勤倾向，
# 靠 prompt 说"宁缺勿滥"挡不住，必须由编排层兜底。
FUSION_JUDGE_N = 15
MAX_SEMANTIC_ADD = 3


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


def _followup(candidates, kb: Knowledge, limit: int = 5,
              asked: set[str] | None = None, explore: int = 0) -> list[str]:
    """证据不足时该问什么：按「能覆盖几个候选」排序，而不是按候选顺序取。

    旧做法是遍历前 3 个候选、各取自己缺的项，结果被「判据最松」的证型带偏：
    胃络瘀阻的主症只有 1 项（gate.min_primary=1），比其他证型少一道门槛，
    更容易挤进 top3，于是「胃痛日久不愈 / 痛如针刺」成了最常见的首问 ——
    患者只说「胃里堵得慌」，医生端却在问瘀血。

    新做法把候选的缺失项放到一起按共享度排序：同一个缺失项若出现在多个候选
    的判据里，答一次就同时推进多条线，信息增益最高；同分时主症优先。
    门槛被放宽过的候选（gate_relaxed）只有在该档没有别的候选时才参与。
    """
    asked = asked or set()
    # 由调用方决定候选范围：正常路径传非 excluded，无线索时传线索级（含 excluded）。
    # 这里再按 tier 过滤一次会把线索级清空，追问就退化成通用问卷。
    pool = list(candidates)
    hard = [c for c in pool if not getattr(c, "gate_relaxed", False)] or pool
    ranked = hard[:3]

    stats: dict[str, dict] = {}
    for i, cand in enumerate(ranked):
        for e in cand.evidence:
            if e.satisfied or e.kind not in ("primary", "secondary"):
                continue
            text = (e.text or "").strip()
            if not text or not e.matched_atoms:
                continue  # 无对应原子的判据项问不出来，也没法判
            if text in asked:
                continue           # 多轮会话里不重复问已经问过的项
            st = stats.setdefault(text, {"shared": 0, "primary": 0, "rank": i})
            st["shared"] += 1
            if e.kind == "primary":
                st["primary"] += 1
            st["rank"] = min(st["rank"], i)

    if not stats:
        return ["胃脘部是否胀闷或疼痛", "食欲与大便情况", "是否怕凉、口干口苦"]

    order = sorted(stats.items(),
                   key=lambda kv: (-kv[1]["shared"], -kv[1]["primary"],
                                   kv[1]["rank"], len(kv[0]), kv[0]))
    core = [text for text, _ in order[: max(limit - explore, 1)]]

    # 探索位：从 top3 之外的候选里各取一个未满足项，并**排在最前面**。
    # 全部押在当前假设上有致命缺陷 —— D 组实测 6 轮后对隐藏症状的覆盖率只有 0.55：
    # 一旦初始假设错了，就永远问不到真证型的判据项，错误假设无法翻盘。
    # 放在末尾没用：调用方每轮只取前两条，探索项根本轮不到。
    if explore > 0:
        front: list[str] = []
        for cand in hard[3:]:
            if len(front) >= explore:
                break
            for e in cand.evidence:
                text = (e.text or "").strip()
                if (e.satisfied or not text or not e.matched_atoms
                        or e.kind not in ("primary", "secondary")):
                    continue
                if text in asked or text in core or text in front:
                    continue
                front.append(text)
                break
        core = front + core

    return core[:limit]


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
    llm_atoms: bool = False,
    atom_table: str = "shortlist",
    asked: set[str] | None = None,
    explore: int = 0,
    min_confirmed_atoms: int | None = None,
    min_score_gap: float | None = None,
    rewrite_targets: tuple[str, ...] = ("patient",),
    backend: str = "json",
    fusion: bool = False,
    fusion_mode: str = "downgrade",
    llm_advice: bool = False,
) -> DiagnosisResult:
    """backend="graph" 时改用图谱知识源，算法链路完全不变。

    默认 "json"；图谱不可达 / 缺凭据时由 GraphKnowledge 构造过程明确抛错，
    不静默回退到 JSON 后端。
    """
    if backend not in ("json", "graph"):
        raise ValueError(f"未知 backend: {backend}，可选 json / graph")
    if fusion and fusion_mode not in ("downgrade", "veto"):
        raise ValueError(f"未知 fusion_mode: {fusion_mode}，可选 downgrade / veto")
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
    if llm_atoms and text:
        # 两条路径互斥（规格 D6）：
        #   LLM 成功 → 文本命中只认 LLM 的判定；词法结果不参与最终命中，也不当提示。
        #     依据：独立集上纯 LLM F1 .816 vs 词法+LLM .777（bootstrap 显著）。
        #     词法的误命中（拉稀→便溏）一旦并进最终集就没人能删，而「已标」提示
        #     还会让模型少报。
        #   LLM 失败 → 整条回退词法，行为与无 LLM 时完全一致。
        from .atom_llm import arbitrate
        names = None
        if atom_table == "shortlist":
            from .atom_shortlist import build as build_shortlist
            names = build_shortlist(text, kb)
            if names is None:
                result.trace.append("短清单不可用，回退全表")
        elif atom_table != "full":
            raise ValueError(f"未知 atom_table: {atom_table}，可选 shortlist / full")

        extra, status = arbitrate(text, kb, llm_cfg, names=names)
        if status.startswith("ok:"):
            external = [h for h in hits if h.source in ("click", "modality")]
            table_note = f"短清单 {len(names)} 个" if names is not None else "全表"
            hits = merge([external, extra])
            result.trace.append(
                f"LLM 仲裁：{len(extra)} 个症状（{status}；{table_note}）"
            )
        else:
            result.trace.append(f"LLM 仲裁未生效，回退词法：{status}")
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
    # 放在闸门之前：证据不足转追问时 top 往往仍在（suspected），
    # 这类患者最需要生活调理，不该因为"不出方"就拿不到建议。
    if llm_advice and top is not None:
        _run_advice(result, top, hits, kb, llm_cfg, profile)
    if top is None:
        # 没有任何证型达到 suspected 时，仍然要能给出追问。
        # 追问只需要"往哪个方向问"，不需要"已经能定哪个证"——
        # 退回线索级候选（m+s≥1）即可。这些候选永远不用于出方，
        # 只服务追问：否则多轮问诊会在第 1 轮就断掉（D 组实测 8/30 卡在这里）。
        leads = [c for c in candidates if c.m + c.s >= 1]
        if not ablation.no_insufficient_gate and leads:
            result.insufficient = True
            result.followup = _followup(leads, kb, asked=asked, explore=explore)
            result.trace.append(
                f"无证型达到疑似，退到线索级（{len(leads)} 个有 ≥1 项证据）生成追问"
            )
        else:
            result.trace.append("5 个证型均不满足判据，不出方")
        result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
        return result

    # 证据充分性闸门：识别到了倾向，不等于证据够开方。
    # 口语输入漏识别时，suspected 档（主症≥2 或 次症≥2，见 diagnose.py:193）会被
    # 恰好满足，pipeline 原本会无条件选方 —— 那是"错答"而不是"少答"。
    # 判据本身一点不动，只在出方前加一道"确证证据"检查。
    if not ablation.no_insufficient_gate:
        # 领先幅度太小说明"能定到这个证，但定不死"——再多问一两个问题比直接出方安全。
        # 单轮场景不启用（信息已经都在文本里，再问也没用），多轮会话才开。
        if min_score_gap:
            rivals = [c for c in candidates if c.tier != "excluded"
                      and c.syndrome_id != top.syndrome_id]
            if rivals and (top.score - rivals[0].score) < min_score_gap:
                result.insufficient = True
                result.followup = _followup(
                    [c for c in candidates if c.tier != "excluded"], kb, asked=asked)
                result.trace.append(
                    f"领先幅度不足（{top.score:.2f} vs {rivals[0].score:.2f} < {min_score_gap}），"
                    f"不出方，继续追问"
                )
                result.advice = compose(result, kb, rewriter=rewriter,
                                        rewrite_targets=rewrite_targets)
                return result
        confirmed_atoms = {h.atom_id for h in hits if h.is_confirmed}
        sufficient = top.tier == "confirmed"
        if not sufficient and ALLOW_SUSPECTED:
            strong_primary = any(
                e.satisfied and set(e.satisfied_by) & confirmed_atoms
                for e in top.evidence if e.kind == "primary"
            )
            need_atoms = min_confirmed_atoms or MIN_CONFIRMED_ATOMS
            sufficient = (
                len(confirmed_atoms) >= need_atoms
                and strong_primary
                and (top.s >= SUSPECTED_MIN_S or top.m >= SUSPECTED_STRONG_M)
            )
        if not sufficient:
            result.insufficient = True
            result.followup = _followup(
                [c for c in candidates if c.tier != "excluded"], kb,
                asked=asked, explore=explore
            )
            result.trace.append(
                f"证据不足：确证原子 {len(confirmed_atoms)} 个"
                f"（需 ≥{need_atoms} 且主症中至少 1 项为确证证据），"
                f"倾向证型 {top.name}（{top.tier}），不出方，改追问"
            )
            result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
            return result
        result.trace.append(f"确证原子 {len(confirmed_atoms)} 个，证据充分度通过")

    # 复合证：结构化输出，不再只写 trace。持平的证型对无法靠打分区分，
    # 生成鉴别追问（只问一方独有的项，问共有的项没有鉴别力）。
    result.composites = detect_composite(candidates)
    if result.composites:
        for c in result.composites:
            note = "证据持平，暂无法区分" if c.tie else f"分差 {c.gap:.2f}"
            result.trace.append(
                f"可能为复合证：{c.primary_name} 兼 {c.secondary_name}（{note}）"
            )
        seen: set[str] = set()
        qs: list[str] = []
        for c in result.composites:
            if not c.tie:
                continue
            for d in c.discriminators:
                if d not in seen:
                    seen.add(d)
                    qs.append(d)
        if qs:
            result.discrimination = qs[:4]
            result.trace.append(f"平分证型需鉴别：{'；'.join(result.discrimination)}")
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

    # 6. 语义召回 + 判定仲裁（规格 §5）。全在闸门之后：证据不足已在上方返回。
    if fusion:
        _run_fusion(result, text or "", hits, top, active, profile, kb, llm_cfg,
                    fusion_mode)

    # 7. 生成
    result.advice = compose(result, kb, rewriter=rewriter, rewrite_targets=rewrite_targets)
    if result.advice.degraded:
        result.trace.extend(result.advice.degraded)
    return result


def _confirm_hint(audit, hits) -> ConfirmHint | None:
    """把判定层的 weakest 变成一条患者能看懂的确认追问。

    只在 weakest 指向本次真实命中的原子时生成（校验层已保证，这里再查一次）。
    优先用 `raw`（原文片段）措辞，避免患者端冒出「胃脘隐痛」这类术语；
    raw 缺失或过长时退回原子名。
    """
    if audit is None or not audit.weakest:
        return None
    for h in hits:
        name = getattr(h, "name", h if isinstance(h, str) else "")
        if name != audit.weakest:
            continue
        raw = (getattr(h, "raw", "") or "").strip()
        cue = raw if 2 <= len(raw) <= 20 else name
        return ConfirmHint(
            atom=name,
            question=f"请再确认一下：你说的「{cue}」是确实存在的吗？",
            confidence=float(getattr(h, "confidence", 0.0)),
            match=getattr(h, "match", ""),
        )
    return None


def _run_advice(result: DiagnosisResult, top, hits, kb, llm_cfg,
                profile=None) -> None:
    """生成证型相关的健康建议。

    与 fusion 解耦（规格 §33）：只依赖 top（证型 + 治法）与 hits，
    不依赖语义召回或判定结论。所以判定失败、证据不足转追问时也能生成。
    """
    advice = advise(top, hits, kb, llm_cfg, profile=profile)
    if advice:
        result.health_advice = advice
        result.trace.append(f"健康建议：生成 {len(advice)} 条（已过治法锚定校验）")
    else:
        result.trace.append("健康建议：生成失败或校验不足，回退模板条款")


def _run_fusion(result: DiagnosisResult, text: str, hits, top, active: set[str],
                profile, kb: Knowledge, llm_cfg, mode: str) -> None:
    """步骤 6：语义召回 → 判定 → 建议。

    三条不变量：
      1 只增不删 —— 语义方单独放在 `semantic_formulas`，绝不从
        `result.recommendations` 里移除任何项（降级档例外，见下）
      2 只能降级 —— `verdict=invalid` 转追问，但不能换证型
      3 新方同样过 `check_formula` —— 新路径不能成为绕过安全层的后门
    """
    if mode != "downgrade":
        raise ValueError(f"未实现的 fusion_mode: {mode}")

    rows, status = recall(text, hits, top, kb)
    result.fusion_status = status
    if not rows:
        result.trace.append(f"语义召回：{status}")
        return
    result.trace.append(f"语义召回：{len(rows)} 首候选（{status}）")

    judged_rows = rows[:FUSION_JUDGE_N]
    outcome = judge(text, hits, top, judged_rows, kb, llm_cfg)
    if outcome is None:
        # 判定失败一律保守：不加任何语义方，推理按原结论走
        result.trace.append("判定未生效：不加语义方，推理按原结论走")
        return
    result.audit = outcome.audit
    result.fusion_status = f"{status}/judged"

    # weakest 现在是稀有且有判别力的信号（干净组空率 0.944、明显矛盾命中
    # 0.944，见规格 §23.2），适合做软提示：只新增一条确认追问，
    # 不拦截出方、不改 recommendations、不动 insufficient。
    hint = _confirm_hint(outcome.audit, hits)
    if hint is not None:
        result.confirm_hints.append(hint)
        result.trace.append(
            f"待确认证据：{hint.atom}（{hint.match or '—'} {hint.confidence:.2f}）"
            f"→ 生成 1 条确认追问"
        )

    if outcome.audit.verdict == "invalid":
        result.insufficient = True
        result.followup = _followup(
            [c for c in result.candidates if c.tier != "excluded"], kb)
        if hint is not None:
            # 证据冲突时最该先问的就是这条；排在通用追问之前
            result.followup.insert(0, hint.question)
        result.recommendations = []
        result.trace.append(
            f"判定为 invalid（最不可靠证据：{outcome.audit.weakest or '未指明'}），"
            f"按降级档不出方，转追问"
        )
        return
    if outcome.audit.verdict == "weak":
        result.trace.append(
            f"判定为 weak（最不可靠证据：{outcome.audit.weakest or '未指明'}），"
            f"保留出方，语义方仅取 match"
        )

    if hint is not None:
        # 出方路径：确认问题进 followup 供多轮会话读取，
        # 患者端另由 compose 渲染独立的【建议确认】块。
        result.followup.append(hint.question)

    by_name = {r["name"]: r for r in judged_rows}
    existing = {r.formula.name for r in result.recommendations}
    result.verdicts.extend(adjudicate_hint(v, hits, kb) for v in outcome.verdicts)

    # 只取正向判定、且未在映射路径出现过的方。
    # 不设下限：正向候选不足 3 首就少输出几首，不为凑满上限放宽纳入标准
    # （用户定调：方在精而不在多）。strong_match 与 match 都算正向，
    # 由下面的排序决定谁先落地。
    eligible = [v for v in outcome.verdicts
                if v.relevance in ("strong_match", "match") and v.name in by_name
                and v.name not in existing]
    # 破平顺序：match 程度 > basis 质量 > sem。
    #   match 程度：strong_match > match
    #   basis 质量：引用功效段原文（具体症状对应）> 只引治法动作词
    #   sem 只作最后破平 —— 实测 sem 对"是否吻合症状"不是有效判据
    #   （系统推荐方 sem 中位 0.681 排在 59 名之后，却可能是正确方）。

    def _rank(v):
        degree = 0 if v.relevance == "strong_match" else 1
        basis_quality = 0 if (v.basis and not v.basis_from_treatment) else 1
        return (degree, basis_quality,
                -float(by_name[v.name].get("sem", 0.0)))

    eligible.sort(key=_rank)
    if len(eligible) > MAX_SEMANTIC_ADD:
        result.trace.append(
            f"语义方候选 {len(eligible)} 首判为正向，最多输出 {MAX_SEMANTIC_ADD} 首"
        )
    # 上限按"成功落地"计数：被安全校验拦掉的方不占名额，否则会出现
    # "取前 3、2 首被拦、最后只剩 1 首"的空转。
    for v in eligible:
        if len(result.semantic_formulas) >= MAX_SEMANTIC_ADD:
            break
        row = by_name[v.name]
        cand = FormulaCandidate(
            name=row["name"], source_kind="ancient",
            composition=list(row.get("composition") or []),
            local_source=row.get("source", ""), local_usage=row.get("usage", ""),
            dosage=row.get("usage", ""), score=float(row.get("sem", 0.0)),
            rank_reason=[f"语义召回 {row.get('sem', 0.0):.2f}", f"依据 {v.basis}"],
            syndrome_id=top.syndrome_id, syndrome_name=top.name,
        )
        report = check_formula(cand, kb, profile=profile, active_atoms=active,
                               syndrome_id=top.syndrome_id,
                               syndrome_name=top.name, raw_text=text)
        if report.action == "block":
            result.trace.append(f"语义方《{cand.name}》命中安全禁忌，不输出")
            continue
        result.semantic_formulas.append(
            FormulaRecommendation(formula=cand, safety=report, is_backup=True))
        existing.add(cand.name)

    if result.semantic_formulas:
        result.trace.append(
            f"语义方落地 {len(result.semantic_formulas)} 首："
            f"{'、'.join(r.formula.name for r in result.semantic_formulas)}"
        )
    else:
        result.trace.append("语义方：判定后无可用候选")
