# -*- coding: utf-8 -*-
"""端到端评测第二步：三臂对比（金标准舌象 / 模型预测舌象 / 无舌象）。

回答两个问题：
  1. 舌象到底贡献多少？      → A 臂 vs C 臂
  2. 视觉误差代价多大、错在哪个原子？→ B 臂 vs A 臂 + 误差归因

前提：`eval/pair_images.py` 已生成 eval/e2e_pairs.jsonl（含配图与预测原子）。
本脚本在 uv 环境跑（不需要 torch），全程关闭 LLM，保证可复现、零 API 消耗。

    uv run python eval/e2e_eval.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from agent.models import AblationConfig  # noqa: E402
from eval.run_eval import eval_case, load_cases  # noqa: E402

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--pairs", default="eval/e2e_pairs.jsonl")
_ap.add_argument("--cases", default="eval/cases.jsonl")
_ap.add_argument("--out", default="eval/e2e_report.md")
_ARGS = _ap.parse_args()

PAIRS = ROOT / _ARGS.pairs
OUT_MD = ROOT / _ARGS.out


def run_arm(case: dict, atoms: list[dict] | None) -> dict:
    """跑一臂。atoms=None 表示不给舌象。"""
    c = dict(case)
    pulse = [a for a in (case.get("modality") or []) if a["source"] == "pulse"]
    if atoms is None:
        c["modality"] = pulse or None
    else:
        c["modality"] = pulse + [{"atom_id": a["atom_id"], "source": "tongue"}
                                 for a in atoms]
    return eval_case(c, AblationConfig())


def main() -> None:
    src = ROOT / _ARGS.cases
    cases = {}
    for line in src.open(encoding="utf-8"):
        if line.strip():
            c = json.loads(line)
            if c.get("modality"):
                cases[c["id"]] = c
    pairs = [json.loads(l) for l in PAIRS.open(encoding="utf-8") if l.strip()]
    print(f"case {len(cases)} 个，配图记录 {len(pairs)} 条")

    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in pairs:
        by_case[r["case_id"]].append(r)

    rows = []
    for cid, recs in sorted(by_case.items()):
        case = cases[cid]
        gold = [{"atom_id": a} for a in recs[0]["gold"]]
        a = run_arm(case, gold)
        c = run_arm(case, None)
        for r in sorted(recs, key=lambda x: x["rank"]):
            b = run_arm(case, r["pred_atoms"])
            rows.append({
                "case": cid, "rank": r["rank"], "d": r["d"], "pool": r["pool"],
                "A_top1": a["checks"].get("top1"), "B_top1": b["checks"].get("top1"),
                "C_top1": c["checks"].get("top1"),
                "A_tier": a["checks"].get("tier"), "B_tier": b["checks"].get("tier"),
                "C_tier": c["checks"].get("tier"),
                "A_pred": a["predicted"], "B_pred": b["predicted"],
                "C_pred": c["predicted"],
                "A_margin": a["margin"], "B_margin": b["margin"],
                "C_margin": c["margin"],
                "gold": recs[0]["gold"],
                "pred_atoms": [x["atom_id"] for x in r["pred_atoms"]],
            })

    def rate(keys, arm):
        vals = [r[f"{arm}_{keys}"] for r in rows if r[f"{arm}_{keys}"] is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)

    print()
    print(f"{'臂':28s}{'证型 top-1':>12s}{'档位一致':>10s}{'排序裕度':>10s}")
    for arm, label in (("A", "A 金标准舌象"), ("B", "B 模型预测舌象"), ("C", "C 无舌象")):
        t, n = rate("top1", arm)
        tr, _ = rate("tier", arm)
        mg = mean([r[f"{arm}_margin"] for r in rows if r[f"{arm}_margin"] is not None])
        print(f"{label:28s}{t:11.0%}{tr:10.0%}{mg:10.3f}   n={n}")

    # 按配对距离分层
    print("\n按配对距离 d 分层（证型 top-1）")
    print(f"{'d':>3s}{'记录数':>8s}{'A':>8s}{'B':>8s}{'C':>8s}")
    for d in sorted({r["d"] for r in rows}):
        sub = [r for r in rows if r["d"] == d]
        cells = []
        for arm in "ABC":
            vals = [r[f"{arm}_top1"] for r in sub if r[f"{arm}_top1"] is not None]
            cells.append(f"{sum(vals)/len(vals):.0%}" if vals else "-")
        print(f"{d:3d}{len(sub):8d}" + "".join(f"{c:>8s}" for c in cells))

    # 误差归因：A 对而 B 错
    bad = [r for r in rows if r["A_top1"] and r["B_top1"] is False]
    print(f"\nA 对但 B 错：{len(bad)} 条")
    miss = Counter()
    for r in bad:
        for a in set(r["gold"]) - set(r["pred_atoms"]):
            miss[a] += 1
    if miss:
        from agent.store import load_knowledge

        kb = load_knowledge()
        print("  漏掉的原子（次数）：" + "、".join(
            f"{kb.atom(a)['name']}×{n}" for a, n in miss.most_common(8)))

    # 写出明细
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# 端到端评测（三臂）\n\n")
        f.write(f"- 样本：{len(cases)} 个 case × 每例 {len(rows)//max(1,len(cases))} 张图 = {len(rows)} 条\n")
        f.write("- 全程关闭 LLM；舌象来自 `tongue_infer` 的真实推理，图像取自留出集\n")
        f.write("- 说明：图文来自不同受试者，本表衡量**视觉误差对辨证的影响**，"
                "不等于临床诊断准确率\n\n")
        f.write("| 臂 | 证型 top-1 | 档位一致 | 平均排序裕度 |\n|---|---|---|---|\n")
        for arm, label in (("A", "金标准舌象"), ("B", "模型预测舌象"), ("C", "无舌象")):
            t, _ = rate("top1", arm)
            tr, _ = rate("tier", arm)
            mg = mean([r[f"{arm}_margin"] for r in rows if r[f"{arm}_margin"] is not None])
            f.write(f"| {label} | {t:.0%} | {tr:.0%} | {mg:.3f} |\n")
        f.write("\n| d | 记录数 | A | B | C |\n|---|---|---|---|---|\n")
        for d in sorted({r["d"] for r in rows}):
            sub = [r for r in rows if r["d"] == d]
            cells = []
            for arm in "ABC":
                vals = [r[f"{arm}_top1"] for r in sub if r[f"{arm}_top1"] is not None]
                cells.append(f"{sum(vals)/len(vals):.0%}" if vals else "-")
            f.write(f"| {d} | {len(sub)} | " + " | ".join(cells) + " |\n")
    print(f"\n已写 {OUT_MD}")


if __name__ == "__main__":
    main()
