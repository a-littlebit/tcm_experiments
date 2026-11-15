"""独立口语集评测（atom_extracting/labeled_all.jsonl）。

与 colloquial_eval.py 的区别
--------------------------
1. 数据来源不同：这批 240 句由**另一个 LLM 生成**、**另一个 Agent 标注**，
   与词表/扩词表/模式的作者不是同一人，用于检验第 11 节的结论是否可泛化。
2. 口径不同：本脚本把「端到端」显式标为不可测 —— 240 句里只有 1~6 例能达到
   指南判据（主症≥2 且次症≥2），分母不足，任何 e2e 数字都是噪声。
   因此主指标是**原子层 P/R/F1**，辅以拒答一致性与否定句假阳性。
3. 额外输出「按命中来源拆解」（exact / fillers / fuzzy / pattern），
   用来回答"召回增益到底来自机制还是来自词表"这个核心问题。

用法
----
    uv run python eval/atom_eval.py                  # dev + holdout + all
    uv run python eval/atom_eval.py --split holdout
    uv run python eval/atom_eval.py --json
    uv run python eval/atom_eval.py --errors 30      # 打印错误明细
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.models import AblationConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "atom_extracting" / "labeled_all.jsonl"

# 沿用第 2 节登记的 go/no-go 线中适用于原子层的三条
THRESHOLDS = {
    "sentence_recall": 0.85,
    "atom_recall": 0.75,
    "atom_precision": 0.85,
    "neg_fp": 0.05,
}


def load_cases(split: str, path: Path | None = None) -> list[dict]:
    p = path or CASES
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows


def predict(row: dict, kb, llm_atoms: bool = False, llm_cfg=None,
            atom_table: str = "shortlist") -> dict:
    res = run(text=row["text"], kb=kb, ablation=AblationConfig(no_ancient=True),
              llm_atoms=llm_atoms, llm_cfg=llm_cfg, atom_table=atom_table)
    hits = [h for h in res.hits if h.source == "text"]
    top = res.top
    insufficient = bool(getattr(res, "insufficient", False))
    return {
        "pred": sorted({h.atom_id for h in hits}),
        "by_source": {h.atom_id: (getattr(h, "match", "") or "exact") for h in hits},
        "got": (top.syndrome_id if (top is not None and not insufficient) else None),
        "tier": top.tier if top is not None else None,
        "insufficient": insufficient,
    }


def evaluate(rows: list[dict], kb, llm_atoms: bool = False, llm_cfg=None,
             atom_table: str = "shortlist") -> dict:
    tp = fp = fn = 0
    pos_total = pos_hit = 0
    neg_total = neg_fp_rows = 0
    ref_total = ref_ok = 0          # 标注为 insufficient 的句子，系统是否也不出方
    e2e_rows = e2e_hit = e2e_alt = 0
    hit_by_source: collections.Counter = collections.Counter()
    miss = collections.Counter()
    extra = collections.Counter()
    failures: list[dict] = []

    for r in rows:
        o = predict(r, kb, llm_atoms, llm_cfg, atom_table)
        pred, exp = set(o["pred"]), set(r["atoms"])
        hit = exp & pred
        miss_a = exp - pred
        extra_a = pred - exp

        tp += len(hit)
        fn += len(miss_a)
        fp += len(extra_a)
        for a in hit:
            hit_by_source[o["by_source"].get(a, "exact")] += 1
        for a in miss_a:
            miss[a] += 1
        for a in extra_a:
            extra[a] += 1

        if exp:
            pos_total += 1
            if hit:
                pos_hit += 1
        if r["kind"] == "neg":
            neg_total += 1
            if pred:
                neg_fp_rows += 1

        # 拒答一致性：标注认为判据不足时，系统是否也不出方
        if r["syndrome"] == "insufficient":
            ref_total += 1
            if o["got"] is None:
                ref_ok += 1

        # 端到端：只统计标注确认了证型的句子（本集极少）
        if r["syndrome"] not in ("insufficient", "ambiguous"):
            e2e_rows += 1
            if o["got"] == r["syndrome"]:
                e2e_hit += 1
        elif r["syndrome"] == "ambiguous":
            e2e_rows += 1
            if o["got"] in (r.get("syndrome_alt") or []):
                e2e_alt += 1

        if miss_a or extra_a:
            failures.append({
                "id": r["id"], "text": r["text"],
                "miss": sorted(miss_a), "extra": sorted(extra_a),
                "got": o["got"], "label_syn": r["syndrome"],
            })

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": len(rows),
        "atom_precision": round(prec, 4),
        "atom_recall": round(rec, 4),
        "atom_f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "sentence_recall": round(pos_hit / pos_total, 4) if pos_total else 0.0,
        "sentence_n": pos_total,
        "neg_fp": round(neg_fp_rows / neg_total, 4) if neg_total else 0.0,
        "neg_n": neg_total,
        "refuse_agreement": round(ref_ok / ref_total, 4) if ref_total else 0.0,
        "refuse_n": ref_total,
        "e2e_n": e2e_rows,
        "e2e_hit": e2e_hit + e2e_alt,
        "hit_by_source": dict(hit_by_source),
        "top_miss": [(kb.atom(a)["name"], c) for a, c in miss.most_common(15)],
        "top_extra": [(kb.atom(a)["name"], c) for a, c in extra.most_common(15)],
        "failures": failures,
        "oov_n": sum(1 for r in rows if r.get("oov")),
    }


def _fmt(tag: str, m: dict) -> str:
    src = m["hit_by_source"]
    tot = sum(src.values()) or 1
    share = " ".join(f"{k}:{v}({v/tot:.0%})" for k, v in sorted(src.items(), key=lambda x: -x[1]))
    lines = [
        f"[{tag}] n={m['n']}",
        f"  原子  P={m['atom_precision']:.3f} R={m['atom_recall']:.3f} F1={m['atom_f1']:.3f}"
        f"  (TP{m['tp']} FP{m['fp']} FN{m['fn']})",
        f"  句子级 ≥1 关键原子 {m['sentence_recall']:.3f}  (n={m['sentence_n']})",
        f"  负向句假阳性 {m['neg_fp']:.3f}  (n={m['neg_n']})",
        f"  拒答一致性 {m['refuse_agreement']:.3f}  (n={m['refuse_n']})",
        f"  端到端 {m['e2e_hit']}/{m['e2e_n']}  ← 分母不足，不作判据",
        f"  命中来源 {share}",
    ]
    if "prompt_tokens" in m:
        n = m["n"] or 1
        lines.append(
            f"  token prompt {m['prompt_tokens']} / completion {m['completion_tokens']}"
            f"（每例 {(m['prompt_tokens'] + m['completion_tokens']) / n:.0f}）"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "holdout", "all"])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--errors", type=int, default=0)
    ap.add_argument("--ablate", default="", choices=["", "expansions", "fuzzy", "patterns", "all"])
    ap.add_argument("--llm-atoms", action="store_true", help="启用 LLM 仲裁层（需 DASHSCOPE_API_KEY）")
    ap.add_argument("--model", default="", help="仲裁层使用的模型名（默认 qwen3.8-flash）")
    ap.add_argument("--cases", default="", help="标注文件路径（默认 labeled_all.jsonl；v2 用 labeled_all_v2.jsonl）")
    ap.add_argument("--atom-table", default="shortlist", choices=["shortlist", "full"])
    ap.add_argument("--tokens", action="store_true", help="统计每例 prompt/completion token")
    args = ap.parse_args()

    kw = {}
    if args.ablate in ("expansions", "all"):
        kw["use_expansions"] = False
    if args.ablate in ("fuzzy", "all"):
        kw["use_fuzzy"] = False
    if args.ablate in ("patterns", "all"):
        kw["use_extra_patterns"] = False
    kb = load_knowledge(**kw)

    path = Path(args.cases) if args.cases else None
    splits = ["dev", "holdout"] if args.split == "all" else [args.split]
    out = {}
    for sp in splits:
        cfg = None
        if args.model:
            from agent.llm import LLMConfig
            cfg = LLMConfig(model=args.model, temperature=0.0)
        if args.tokens:
            from agent.llm import usage_summary
            before = usage_summary()
            out[sp] = evaluate(load_cases(sp, path), kb, args.llm_atoms, cfg, args.atom_table)
            after = usage_summary()
            out[sp]["prompt_tokens"] = after["prompt_tokens"] - before["prompt_tokens"]
            out[sp]["completion_tokens"] = after["completion_tokens"] - before["completion_tokens"]
        else:
            out[sp] = evaluate(load_cases(sp, path), kb, args.llm_atoms, cfg, args.atom_table)

    if args.json:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "failures"}
                          for k, v in out.items()}, ensure_ascii=False, indent=2))
        return 0

    for sp in splits:
        print(_fmt(sp, out[sp]))

    if "dev" in out and "holdout" in out:
        a, b = out["dev"], out["holdout"]
        print()
        print("门槛判定（以 holdout 为准，dev 仅参考）")
        for key, lab in (("sentence_recall", "句子级≥1原子"), ("atom_recall", "原子 recall"),
                         ("atom_precision", "原子 precision"), ("neg_fp", "负向假阳性")):
            v, th = b[key], THRESHOLDS[key]
            ok = (v >= th) if key != "neg_fp" else (v <= th)
            print(f"  {lab:14s} holdout={v:.3f} 门槛{'>=' if key!='neg_fp' else '<='}{th} "
                  f"{'PASS' if ok else 'FAIL'}   (dev={a[key]:.3f})")
        print()
        print("漏识别前 15（holdout）：", out["holdout"]["top_miss"])
        print("多识别前 15（holdout）：", out["holdout"]["top_extra"])
        print("OOV 句数：dev", out["dev"]["oov_n"], "holdout", out["holdout"]["oov_n"])

    if args.errors:
        for sp in splits:
            print(f"\n===== {sp} 错误明细（前 {args.errors} 条）=====")
            for f in out[sp]["failures"][:args.errors]:
                print(f"{f['id']} got={f['got']} label={f['label_syn']}")
                print(f"   {f['text']}")
                if f["miss"]:
                    print("   漏:", [kb.atom(x)["name"] for x in f["miss"]])
                if f["extra"]:
                    print("   多:", [kb.atom(x)["name"] for x in f["extra"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
