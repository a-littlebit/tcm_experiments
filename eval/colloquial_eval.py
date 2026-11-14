"""口语输入评测：文本 → 症状原子 → 证型，三段指标。

用法
----
    uv run python eval/colloquial_eval.py              # dev + holdout
    uv run python eval/colloquial_eval.py --split dev  # 调参只看 dev
    uv run python eval/colloquial_eval.py --json

口径
----
- 句子级有原子率：pos 句里 pred ∩ expected 非空的比例（expected 非空的句才有意义）
- 原子级 P/R/F1：按 (句 id, 原子 id) 累计 TP/FP/FN
- 负向假阳性率：neg 句出现「expected 之外」原子的比例
- 端到端：expected 为证型 id 的句子，top == expected 记命中；
           expected == insufficient 的句子，不出方记「正确拒答」
- 方向错误出方：出了方但（不该出方 or 证型不符）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.models import AblationConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "colloquial_cases.jsonl"

# 第 2 节预先登记的 go/no-go 线
THRESHOLDS = {
    "sentence_recall": 0.85,   # 句子级「≥1 个关键原子」
    "atom_recall": 0.75,
    "atom_precision": 0.85,
    "neg_fp": 0.05,            # 负向句假阳性率上限
    "e2e": 0.60,               # 端到端证型一致
    "wrong_direction": 0,      # 方向错误出方，必须 0
}


def load_cases(split: str) -> list[dict]:
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows


def predict(row: dict, kb) -> dict:
    res = run(
        text=row["text"],
        kb=kb,
        ablation=AblationConfig(no_ancient=True),
    )
    pred = sorted({h.atom_id for h in res.hits if h.source == "text"})
    top = res.top
    insufficient = bool(getattr(res, "insufficient", False))
    got = top.syndrome_id if (top is not None and not insufficient) else None
    return {
        "pred": pred,
        "got": got,
        "tier": top.tier if top is not None else None,
        "insufficient": insufficient,
        "hits": [(h.atom_id, h.match if hasattr(h, "match") else "", round(h.confidence, 2)) for h in res.hits],
    }


def evaluate(rows: list[dict], kb) -> dict:
    tp = fp = fn = 0
    pos_total = pos_hit = 0
    neg_total = neg_fp = 0
    e2e_total = e2e_hit = 0
    refuse_total = refuse_ok = 0
    wrong_dir = 0
    failures: list[dict] = []
    oov_rows = 0

    for row in rows:
        out = predict(row, kb)
        expected = set(row["atoms"])
        pred = set(out["pred"])
        if row.get("oov"):
            oov_rows += 1

        if row["kind"] == "neg":
            neg_total += 1
            if pred - expected:
                neg_fp += 1
                failures.append({"id": row["id"], "why": f"负向假阳性 {sorted(pred - expected)}",
                                 "pred": sorted(pred), "exp": sorted(expected)})
        else:
            if expected:
                pos_total += 1
                if pred & expected:
                    pos_hit += 1

        tp += len(pred & expected)
        fp += len(pred - expected)
        fn += len(expected - pred)

        want = row["syndrome"]
        if want == "insufficient":
            refuse_total += 1
            if out["got"] is None:
                refuse_ok += 1
            else:
                wrong_dir += 1
                failures.append({"id": row["id"], "why": f"不该出方却出了 {out['got']}",
                                 "pred": sorted(pred), "exp": sorted(expected)})
        else:
            e2e_total += 1
            if out["got"] == want:
                e2e_hit += 1
            else:
                if out["got"] is not None:
                    wrong_dir += 1
                failures.append({"id": row["id"], "why": f"证型 {out['got']} ≠ {want}",
                                 "pred": sorted(pred), "exp": sorted(expected)})

        missing = sorted(expected - pred)
        if missing:
            failures.append({"id": row["id"], "why": f"漏 {missing}",
                             "pred": sorted(pred), "exp": sorted(expected)})

    def ratio(a: int, b: int) -> float:
        return round(a / b, 4) if b else 0.0

    return {
        "n": len(rows),
        "sentence_recall": ratio(pos_hit, pos_total),
        "pos_sentences": pos_total,
        "atom_precision": ratio(tp, tp + fp),
        "atom_recall": ratio(tp, tp + fn),
        "atom_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "tp": tp, "fp": fp, "fn": fn,
        "neg_fp": ratio(neg_fp, neg_total),
        "neg_sentences": neg_total,
        "e2e": ratio(e2e_hit, e2e_total),
        "e2e_total": e2e_total,
        "refuse_ok": ratio(refuse_ok, refuse_total),
        "refuse_total": refuse_total,
        "wrong_direction": wrong_dir,
        "oov_rows": oov_rows,
        "failures": failures,
    }


def verdict(m: dict) -> list[tuple[str, bool, str]]:
    checks = [
        ("句子级有原子率", m["sentence_recall"] >= THRESHOLDS["sentence_recall"],
         f"{m['sentence_recall']:.3f} ≥ {THRESHOLDS['sentence_recall']}"),
        ("原子级 recall", m["atom_recall"] >= THRESHOLDS["atom_recall"],
         f"{m['atom_recall']:.3f} ≥ {THRESHOLDS['atom_recall']}"),
        ("原子级 precision", m["atom_precision"] >= THRESHOLDS["atom_precision"],
         f"{m['atom_precision']:.3f} ≥ {THRESHOLDS['atom_precision']}"),
        ("负向假阳性率", m["neg_fp"] <= THRESHOLDS["neg_fp"],
         f"{m['neg_fp']:.3f} ≤ {THRESHOLDS['neg_fp']}"),
        ("端到端证型一致", m["e2e"] >= THRESHOLDS["e2e"],
         f"{m['e2e']:.3f} ≥ {THRESHOLDS['e2e']}"),
        ("方向错误出方", m["wrong_direction"] <= THRESHOLDS["wrong_direction"],
         f"{m['wrong_direction']} ≤ {THRESHOLDS['wrong_direction']}"),
    ]
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "holdout", "all"])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--show-failures", type=int, default=0)
    ap.add_argument(
        "--ablate", default="none",
        choices=["none", "all", "expansions", "fuzzy", "patterns"],
        help="机制消融：all=全关（等价改造前）；expansions/fuzzy/patterns=只关一项",
    )
    args = ap.parse_args()

    # 消融只关文本归一的三层，不动判据与闸门
    flags = {
        "use_expansions": args.ablate not in ("all", "expansions"),
        "use_fuzzy": args.ablate not in ("all", "fuzzy"),
        "use_extra_patterns": args.ablate not in ("all", "patterns"),
    }
    kb = load_knowledge(**flags)
    splits = ["dev", "holdout"] if args.split == "all" else [args.split]
    out = {}
    all_pass = True
    for split in splits:
        m = evaluate(load_cases(split), kb)
        out[split] = m
        if args.json:
            continue
        print(f"\n=== {split}（{m['n']} 句）===")
        print(f"句子级有原子率 {m['sentence_recall']:.3f} ({m['pos_sentences']} 句正例)")
        print(f"原子级 P/R/F1  {m['atom_precision']:.3f} / {m['atom_recall']:.3f} / {m['atom_f1']:.3f}"
              f"  (TP {m['tp']} / FP {m['fp']} / FN {m['fn']})")
        print(f"负向假阳性率   {m['neg_fp']:.3f} ({m['neg_sentences']} 句)")
        print(f"端到端一致     {m['e2e']:.3f} (目标 {m['e2e_total']} 句)")
        print(f"正确拒答       {m['refuse_ok']:.3f} (应拒 {m['refuse_total']} 句)")
        print(f"方向错误出方   {m['wrong_direction']}  |  OOV 句 {m['oov_rows']}")
        for name, ok, detail in verdict(m):
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
            all_pass = all_pass and ok
        if args.show_failures:
            print("  失败样例：")
            for f in m["failures"][:args.show_failures]:
                print(f"    {f['id']} {f['why']}")
                print(f"      pred={f['pred']}")
                print(f"      exp ={f['exp']}")

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
