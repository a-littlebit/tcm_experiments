"""端到端评测：文本 → 证型 → 方剂。

与 `eval/atom_eval.py` 的分工
----------------------------
- atom_eval：测「文本 → 症状原子」，用 240 句独立集，指标是原子级 P/R
- 本脚本：测「文本 → 证型 → 方剂」，用受控采样的多症状样本（`cases_a.jsonl`）

为什么要多症状
--------------
单句口语平均只有 1.65 个原子，而判据要「主症≥2 且 次症≥2」，240 句里 88% 连
判据都凑不满 —— 在那个数据上测端到端只会得到"几乎全部拒答"，测不出东西。

指标
----
- 出方率 / 证型 Top-1 / 方剂命中 / 方向错误（出了方但证型错，安全指标）
- 复合证触发数、平分（tie）数
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm import LLMConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "e2e" / "cases_a.jsonl"


def evaluate(rows: list[dict], kb, llm_atoms: bool, cfg) -> dict:
    n = len(rows)
    out_f = top1 = formula = wrong = refuse = 0
    composites = ties = 0
    fails = []
    for r in rows:
        res = run(text=r["text"], kb=kb, llm_atoms=llm_atoms, llm_cfg=cfg)
        gold = r["expected"]["syndrome"]
        fam = set(r["expected"]["formula_family"])
        composites += len(res.composites)
        ties += sum(1 for c in res.composites if c.tie)
        if not res.recommendations:
            refuse += 1
            fails.append((r["id"], "拒答", res.top.name if res.top else "无候选"))
            continue
        out_f += 1
        got = res.top.syndrome_id if res.top else None
        if got == gold:
            top1 += 1
        else:
            wrong += 1
            fails.append((r["id"], "证型错", f"{res.top.name} ← 应为 {r['expected']['syndrome_name']}"))
        names = {x.formula.name for x in res.recommendations
                 if x.formula.source_kind == "guideline" and not x.is_backup}
        if names & fam:
            formula += 1
    return {
        "n": n, "出方": out_f, "拒答": refuse,
        "证型Top1": top1, "方剂命中": formula, "方向错误": wrong,
        "证型准确率": round(top1 / n, 3),
        "方剂命中率": round(formula / n, 3),
        "出方率": round(out_f / n, 3),
        "复合触发": composites, "平分": ties,
        "失败明细": fails,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--llm-atoms", action="store_true")
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    kb = load_knowledge()
    rows = [json.loads(x) for x in Path(args.cases).read_text(encoding="utf-8").splitlines()
            if x.strip()]
    cfg = LLMConfig(model=args.model, temperature=0.0)
    m = evaluate(rows, kb, args.llm_atoms, cfg)
    print(f"样本 {m['n']} | 出方 {m['出方']}（{m['出方率']:.0%}）| 拒答 {m['拒答']}")
    print(f"证型 Top-1 {m['证型Top1']}/{m['n']} = {m['证型准确率']:.3f}")
    print(f"方剂命中   {m['方剂命中']}/{m['n']} = {m['方剂命中率']:.3f}")
    print(f"方向错误   {m['方向错误']} | 复合触发 {m['复合触发']}（其中平分 {m['平分']}）")
    if args.show:
        print("\n失败样例：")
        for x in m["失败明细"][:args.show]:
            print("  ", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
