"""命令行入口。

示例
----
    uv run python main.py "最近吃不下饭，肚子胀，大便不成形，没力气"
    uv run python main.py "胃胀，两胁胀，爱叹气" --pregnant
    uv run python main.py --click L1-S008,L1-S014,L1-S001 --tongue L1-T002 --pulse L1-P001
    uv run python main.py "..." --json
"""

from __future__ import annotations

import argparse
import json
import sys

from agent.models import PatientProfile
from agent.pipeline import run


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.replace("，", ",").split(",") if v.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="中医脾胃专病辅助诊疗 Agent")
    ap.add_argument("text", nargs="?", default="", help="患者症状的口语描述")
    ap.add_argument("--click", help="点选的 L1 症状 id，逗号分隔")
    ap.add_argument("--interactive", action="store_true",
                    help="判不出或仅疑似时，在控制台逐条追问缺失判据并重新判定")
    ap.add_argument("--tongue", help="舌象模型输出的 L1 id，逗号分隔")
    ap.add_argument("--tongue-image",
                    help="舌象照片路径：自动跑双分辨率模型（224+384），"
                         "与 --tongue 手动给的 id 合并")
    ap.add_argument("--tongue-shape", action="store_true",
                    help="舌象推理同时输出舌形原子（齿痕/裂纹等）。"
                         "默认关闭：舌形跨源易过检（实测会给 0.99 假阳性）")
    ap.add_argument("--tongue-fix",
                    help="医生对舌象识别的逐项修正，如 \"L1-T018:absent,L1-T007:present\"")
    ap.add_argument("--reviewer", default="医生", help="修正人（写进审计日志）")
    ap.add_argument("--review-log", default=".cache/tongue_reviews.jsonl",
                    help="修正审计日志路径（追加写）")
    ap.add_argument("--pulse", help="脉象仪输出的 L1 id，逗号分隔")
    ap.add_argument("--pulse-report",
                    help="脉象仪报告里的脉名，逗号分隔，如 \"弦,沉细\"；"
                         "「平」按正常处理，复合脉自动拆成多原子")
    ap.add_argument("--pulse-raw", help="设备原始报告（左右手寸关尺等），仅留档不参与判定")
    ap.add_argument("--pregnant", action="store_true", help="妊娠状态")
    ap.add_argument("--lactating", action="store_true", help="哺乳期")
    ap.add_argument("--age", type=int, help="年龄")
    ap.add_argument("--condition", action="append", default=[], help="既往史，可重复")
    ap.add_argument("--llm", action="store_true", help="用 LLM 改写患者端措辞（默认走模板）")
    ap.add_argument("--llm-all", action="store_true", help="患者端与医生端都用 LLM 改写")
    ap.add_argument(
        "--llm-atoms",
        action="store_true",
        help="用 LLM 做症状识别（无 key 自动回退词法）",
    )
    ap.add_argument(
        "--llm-model",
        help="覆盖 LLM 模型名（默认 qwen3.8-flash；额度用尽时可换 kimi-k3.1-pro / qwen4-max）",
    )
    ap.add_argument(
        "--atom-table",
        default="shortlist",
        choices=["shortlist", "full"],
        help="LLM 看到的原子表规模：shortlist 约 28 个（默认）/ full 69 个",
    )
    ap.add_argument(
        "--fusion", action="store_true",
        help="启用典籍语义召回 + 最终融合仲裁（需 DASHSCOPE_API_KEY 与已构建的 "
             ".cache/ancient_func_emb.npy；任一缺失自动保守回退）。"
             "只影响「候选方与判定」，不含健康建议——后者用 --llm-advice",
    )
    ap.add_argument(
        "--llm-advice", action="store_true",
        help="用 LLM 生成证型相关健康建议（独立于 --fusion；"
             "证据不足转追问时也会生成。失败自动回退模板条款）",
    )
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--trace", action="store_true", help="显示推理轨迹")
    ap.add_argument("--scope", action="store_true", help="打印本系统的能力范围声明")
    ap.add_argument(
        "--ancient-k", type=int, default=2,
        help="古籍佐证方展开条数（默认 2，索引池内按融合分降序取；"
             "不改变辨证、指南方与安全校验，仅用于查看扩大的候选池）",
    )
    ap.add_argument(
        "--backend", choices=("json", "graph"), default="json",
        help="知识源后端：json（默认，静态索引 + 本地知识 JSON）或 "
             "graph（Neo4j 图谱，需 NEO4J_PASSWORD 与已导入的快照）",
    )
    args = ap.parse_args(argv)

    if args.scope:
        from agent.store import load_knowledge

        sc = load_knowledge().syndromes.get("scope") or {}
        print(f"【范围】{sc.get('statement','')}")
        print(f"【注意】{sc.get('not_a','')}")
        print()
        print(f"病种：{'、'.join(sc.get('diseases') or [])}（{sc.get('source_count')} 份文档）")
        print(f"证型：{sc.get('syndrome_count')} 个 —— {'、'.join(sc.get('syndrome_names') or [])}")
        print(f"判据来源：{'；'.join(sc.get('sources') or [])}")
        print()
        print("覆盖：")
        for x in sc.get("covered") or []:
            print(f"  ✓ {x}")
        print("不覆盖：")
        for x in sc.get("excluded") or []:
            print(f"  × {x}")
        return 0

    tongue_hits: dict[str, float] = {a: 0.85 for a in _split(args.tongue)}
    review = None
    if args.tongue_image or args.tongue_fix:
        try:
            from agent.tongue_infer import ATOM_NAME, infer_any_full, summarize
            from agent.tongue_review import ABSENT, PRESENT, apply, parse_fixes

            res = (infer_any_full(args.tongue_image, with_shape=args.tongue_shape)
                   if args.tongue_image else {"atoms": [], "status": {}})
            q = res.get("quality") or {}
            if res.get("rejected"):
                # 图不合格就明确拒绝，不硬猜——这是最容易被现场击穿的地方
                why = "；".join(i["message"] for i in q.get("issues", []))
                print(f"[舌象] 照片质量不合格，未做识别：{why}", file=sys.stderr)
                print(f"[舌象] 本次判定不含舌象证据", file=sys.stderr)
            elif q.get("level") == "warn":
                why = "；".join(i["message"] for i in q.get("issues", []))
                print(f"[舌象] 注意：{why}（结果可能不准，可让医生核对）",
                      file=sys.stderr)
            # 证据层：模型状态 + 医生修正 → 最终状态（原始输出不覆盖）
            model_status = dict(res.get("status") or {})
            fixes = parse_fixes(args.tongue_fix) if args.tongue_fix else {}
            review = apply(model_status, fixes, args.reviewer)

            from agent.tongue_review import merge_modality

            tongue_hits = {m["atom_id"]: m["confidence"]
                           for m in merge_modality(res.get("atoms", []), [], review)}

            print(f"[舌象] 识别到 {len(tongue_hits)} 项："
                  + "、".join(f"{a}({c:.2f})" for a, c in tongue_hits.items()),
                  file=sys.stderr)
            if review.changed:
                detail = "、".join(
                    f"{ATOM_NAME.get(e.atom_id, e.atom_id)}→"
                    f"{'有' if e.after == PRESENT else ('无' if e.after == ABSENT else '未评估')}"
                    for e in review.edits)
                print(f"[舌象] {args.reviewer}修正 {len(review.edits)} 项：{detail}",
                      file=sys.stderr)
                try:
                    log = __import__("pathlib").Path(args.review_log)
                    log.parent.mkdir(parents=True, exist_ok=True)
                    import json as _json
                    with log.open("a", encoding="utf-8") as fh:
                        fh.write(_json.dumps(review.as_dict(), ensure_ascii=False) + "\n")
                except Exception as e:                 # 日志失败不影响判定
                    print(f"[舌象] 审计日志写入失败（{type(e).__name__}）", file=sys.stderr)
            # 把「看了没有」和「没看」分开说，别让缺省被读成阴性
            st = summarize(review.status)
            if st["absent"]:
                print(f"[舌象] 已评估、未见：{'、'.join(st['absent'])}",
                      file=sys.stderr)
            if st["not_assessed"]:
                print(f"[舌象] 未评估：{'、'.join(st['not_assessed'])}"
                      f"（模型无此项或未开启舌形）", file=sys.stderr)
        except Exception as e:                     # 降级：不影响文本辨证
            print(f"[舌象] 图片识别不可用（{type(e).__name__}: {e}），"
                  f"本次判定不含舌象证据", file=sys.stderr)

    pulse_ids = list(_split(args.pulse))
    pulse_map = None
    if args.pulse_report:
        from agent.pulse_map import map_labels

        pulse_map = map_labels(args.pulse_report)
        pulse_ids += [a for a in pulse_map.atoms if a not in pulse_ids]
        detail = "、".join(f"{k}→{'/'.join(v) or '正常'}"
                           for k, v in pulse_map.used.items())
        print(f"[脉象] 报告解析：{detail or '（空）'}", file=sys.stderr)
        if pulse_map.normal:
            print("[脉象] 设备报「平」——按正常脉处理，不加入任何脉象原子",
                  file=sys.stderr)
        if pulse_map.unmapped:
            print(f"[脉象] 未能映射的名称：{'、'.join(pulse_map.unmapped)}"
                  f"（已忽略，请确认是否需要在词表中补充）", file=sys.stderr)
        if args.pulse_raw:
            print(f"[脉象] 原始报告已留档：{args.pulse_raw}", file=sys.stderr)

    modality = [
        *({"atom_id": a, "source": "tongue", "confidence": c}
          for a, c in tongue_hits.items()),
        *({"atom_id": a, "source": "pulse", "confidence": 0.85} for a in pulse_ids),
    ]

    profile = PatientProfile(
        pregnant=args.pregnant,
        lactating=args.lactating,
        age=args.age,
        conditions=list(args.condition),
    )

    # 只在该开关显式给出时构造，未给则沿用各模块的默认模型。
    llm_cfg = None
    if args.llm_model:
        from agent.llm import LLMConfig

        llm_cfg = LLMConfig(model=args.llm_model)

    def _diagnose(clicked_ids):
        return run(
            text=args.text,
            clicked=clicked_ids,
            modality=modality or None,
            profile=profile,
            top_k_ancient=max(1, args.ancient_k),
            backend=args.backend,
            use_llm=args.llm or args.llm_all,
            llm_atoms=args.llm_atoms,
            llm_cfg=llm_cfg,
            atom_table=args.atom_table,
            fusion=args.fusion,
            llm_advice=args.llm_advice,
            rewrite_targets=("patient", "clinician") if args.llm_all else ("patient",),
        )

    clicked = _split(args.click)
    result = _diagnose(clicked)

    # 控制台追问：判不出或只是疑似时，按"最接近的证型缺哪几项"逐条问，
    # 回答为正的补进 clicked 再判一次。这不是新能力，只是把已经算出来的
    # missing_for_confirm / 证据项接回输入端。
    if args.interactive:
        from agent.store import load_knowledge

        _by_name = {v.get("name"): k for k, v in load_knowledge().symptoms.items()}
        for rnd in range(3):
            if result.halted:
                break
            top = result.top
            if top is not None and top.tier == "confirmed":
                break
            target = top or (max(result.candidates, key=lambda c: c.score)
                             if result.candidates else None)
            if target is None:
                break
            asks = [e for e in target.evidence
                    if e.kind in ("primary", "secondary")
                    and not e.satisfied and e.missing][:3]
            if not asks:
                break
            print()
            print(f"[追问 {rnd + 1}] 目前最接近：{target.name}"
                  f"（{target.tier}，得分 {target.score:.2f}）")
            added: list[str] = []
            stop_ask = False
            for i, e in enumerate(asks, 1):
                try:
                    ans = input(f"  {i}. 是否有「{e.text}」？（y/n，回车跳过，q 退出）")
                except EOFError:
                    # 管道输入耗尽（非交互场景）时不要中断整个程序，
                    # 按"不再回答"处理，照常输出结论。
                    ans = "q"
                ans = ans.strip().lower()
                if ans == "q":
                    print("（停止追问，按当前信息出结论）")
                    stop_ask = True
                    break
                if ans in ("y", "yes", "是", "有"):
                    # e.missing 存的是症状名称，要换成 L1 id 才能回灌
                    added += [_by_name[n] for n in e.missing if n in _by_name]
            if not added:
                print("  未补充新症状，按当前信息出结论。")
                break
            # 即使用户中途停止，已经答"有"的那几条也要用上再出结论
            print(f"  补充 {len(added)} 项症状，重新判定……")
            clicked = clicked + added
            result = _diagnose(clicked)
            if stop_ask:
                break
        else:
            print("\n（追问已达 3 轮上限）")

    if args.json:
        payload = {
            "halted": result.halted,
            "red_flags": result.red_flags,
            "hits": [
                {"id": h.atom_id, "name": h.name, "source": h.source,
                 "confidence": h.confidence, "raw": h.raw}
                for h in result.hits
            ],
            "tongue_review": review.as_dict() if review else None,
            "pulse_map": (pulse_map.as_dict() if pulse_map else None),
            "pulse_raw": args.pulse_raw,
            "candidates": [
                {"id": c.syndrome_id, "name": c.name, "tier": c.tier,
                 "score": c.score, "m": c.m, "s": c.s, "t_ratio": c.t_ratio,
                 "missing": c.missing_for_confirm, "notes": c.notes}
                for c in result.candidates
            ],
            "recommendations": [
                {"name": r.formula.name, "kind": r.formula.source_kind,
                 "evidence": r.formula.evidence_level, "strength": r.formula.strength,
                 "composition": r.formula.composition, "dosage": r.formula.dosage,
                 "course": r.formula.course, "source": r.formula.local_source,
                 "rank_reason": r.formula.rank_reason,
                 "action": r.safety.action, "is_backup": r.is_backup,
                 "disabled_reason": r.disabled_reason,
                 "findings": [
                     {"rule": f.rule_id, "level": f.level, "category": f.category,
                      "herb": f.herb, "reason": f.reason}
                     for f in r.safety.findings
                 ]}
                for r in result.recommendations
            ],
            "advice": {
                "patient": result.advice.patient_text if result.advice else "",
                "clinician": result.advice.clinician_text if result.advice else "",
                "citations": result.advice.citations if result.advice else [],
            },
            "composites": [
                {"primary": c.primary_name, "secondary": c.secondary_name,
                 "gap": c.gap, "tie": c.tie, "discriminators": c.discriminators}
                for c in result.composites
            ],
            "discrimination": result.discrimination,
            "semantic_formulas": [
                {"name": r.formula.name, "source": r.formula.local_source,
                 "basis": next((x.replace("依据 ", "") for x in r.formula.rank_reason
                                if x.startswith("依据 ")), ""),
                 "action": r.safety.action}
                for r in result.semantic_formulas
            ],
            "audit": ({"verdict": result.audit.verdict,
                       "weakest": result.audit.weakest,
                       "note": result.audit.note} if result.audit else None),
            "verdicts": [
                {"name": v.name, "relevance": v.relevance, "basis": v.basis,
                 "hint": v.syndrome_hint, "hint_tier": v.syndrome_hint_tier}
                for v in result.verdicts
            ],
            "health_advice": [
                {"text": a.text, "basis": a.basis} for a in result.health_advice
            ],
            "confirm_hints": [
                {"atom": h.atom, "question": h.question,
                 "confidence": h.confidence, "match": h.match}
                for h in result.confirm_hints
            ],
            "fusion_status": result.fusion_status,
            "trace": result.trace,
            "degraded": result.advice.degraded if result.advice else [],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.trace:
        print("— 推理轨迹 —")
        for t in result.trace:
            print(f"  · {t}")
        print()

    if result.advice:
        print(result.advice.patient_text)
        print()
        print("=" * 68)
        print()
        print(result.advice.clinician_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
