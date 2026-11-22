# -*- coding: utf-8 -*-
"""短清单三路归因：每条通路召回了什么、LLM 最终选中了谁。

回答三个问题：
  1. LLM 选中的原子里，各通路覆盖了多少（重叠贡献）
  2. 只被某一条通路召回、且被 LLM 选中的有多少（独占贡献）
  3. 独占贡献里有多少是金标准（真实收益，而非噪声）

用法（需要 torch + DASHSCOPE_API_KEY，缓存命中时不消耗额度）：

    /d/workspace/env/miniconda3/envs/py310/python.exe eval/channel_attribution.py \
        --cases eval/atom_extracting/labeled_all.jsonl --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import atom_shortlist as SL  # noqa: E402
from agent.atom_llm import arbitrate  # noqa: E402
from agent.llm import LLMConfig  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

PATHS = ("分句语义", "整句语义", "整句字面", "修饰常驻")


def path_sets(text: str, kb) -> dict[str, set[str]]:
    """复刻 build() 的三路逻辑，但保留每条通路各自的命中集合。"""
    names, mat = SL._vectors(kb)
    enc = SL._encoder()
    order = {s["name"]: s["id"] for s in SL._atoms(kb)}

    def to_ids(ns: list[str]) -> set[str]:
        return {order[n] for n in ns if n in order}

    out: dict[str, set[str]] = {}
    clause: set[str] = set()
    for c in SL._clauses(text):
        v = SL._as_lists(enc.encode([c], normalize_embeddings=True))[0]
        clause |= to_ids(SL._top_k(names, mat, v, SL.K_CLAUSE))
    out["分句语义"] = clause

    v = SL._as_lists(enc.encode([text], normalize_embeddings=True))[0]
    out["整句语义"] = to_ids(SL._top_k(names, mat, v, SL.K_SENT))

    q = SL._bigrams(text)
    scored = []
    for s in SL._atoms(kb):
        score = SL._dice(q, SL._bigrams(SL._lex_descriptor(s)))
        if score >= SL.LEX_FLOOR:
            scored.append((score, s["name"]))
    scored.sort(reverse=True)
    out["整句字面"] = to_ids([n for _, n in scored[:SL.K_SENT]])

    out["修饰常驻"] = set(SL._modifier_names(kb)) & {s["name"] for s in SL._atoms(kb)}
    out["修饰常驻"] = {order[n] for n in out["修饰常驻"] if n in order}
    return out


def run_one(row: dict, kb, cfg) -> dict:
    ps = path_sets(row["text"], kb)
    union = set().union(*ps.values())
    names = sorted(union, key=lambda a: list(kb.symptoms).index(a))
    names = [kb.atom(a)["name"] for a in names]
    hits, status = arbitrate(row["text"], kb, cfg, names=names)
    sel = {h.atom_id for h in hits}
    return {
        "id": row["id"], "text": row["text"], "split": row.get("split"),
        "gold": list(row.get("atoms") or []),
        "paths": {k: sorted(v) for k, v in ps.items()},
        "shortlist": sorted(union),
        "selected": sorted(sel),
        "status": status,
        "outside": sorted(sel - union),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="eval/atom_extracting/labeled_all.jsonl")
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="eval/shortlist_attribution.json")
    args = ap.parse_args()

    kb = load_knowledge()
    rows = [json.loads(l) for l in Path(args.cases).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    cfg = LLMConfig(model=args.model, temperature=0.0)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda r: run_one(r, kb, cfg), rows))

    ok = [r for r in results if r["status"].startswith("ok:")]
    print(f"样本 {len(results)} 条，LLM 成功 {len(ok)} 条"
          f"（状态：{dict(Counter(r['status'].split(':')[0] for r in results))}）")

    stat = {p: Counter() for p in PATHS}
    path_count = Counter()
    total_sel = total_sel_gold = 0
    outside = 0
    missed_gold = Counter()

    for r in ok:
        gold, sel = set(r["gold"]), set(r["selected"])
        ps = {p: set(r["paths"][p]) for p in PATHS}
        total_sel += len(sel)
        total_sel_gold += len(sel & gold)
        outside += len(set(r["outside"]))
        for a in sel:                      # 按原子统计，不是按句
            path_count[sum(1 for p in PATHS if a in ps[p])] += 1

        for a in gold - set(r["shortlist"]):
            missed_gold[a] += 1

        for p in PATHS:
            others = set().union(*[ps[q] for q in PATHS if q != p])
            stat[p]["gold"] += len(gold & ps[p])
            stat[p]["gold_unique"] += len((gold & ps[p]) - others)
            stat[p]["sel"] += len(sel & ps[p])
            stat[p]["sel_unique"] += len((sel & ps[p]) - others)
            stat[p]["sel_unique_gold"] += len((sel & ps[p]) - others & gold) \
                if False else len(((sel & ps[p]) - others) & gold)
            stat[p]["sel_gold"] += len(sel & ps[p] & gold)
            stat[p]["nominated"] += len(ps[p])

    n = len(ok)
    print(f"\nLLM 共选中 {total_sel} 个原子（其中金标准 {total_sel_gold}，"
          f"短清单外 {outside}），平均 {total_sel / max(1, n):.2f} 个/句")
    print("\n| 通路 | 提名总数 | 覆盖金标准 | 独占召回金标准 | 覆盖被选中 | 其中正确 | 独占且被选中 | 独占+被选中+正确 |")
    print("|---|---|---|---|---|---|---|---|")
    for p in PATHS:
        s = stat[p]
        print(f"| {p} | {s['nominated']} | {s['gold']} | {s['gold_unique']} | "
              f"{s['sel']} | {s['sel_gold']} | {s['sel_unique']} | {s['sel_unique_gold']} |")

    print("\n被选中原子的通路覆盖数分布（0=清单外）：",
          dict(sorted(path_count.items())))
    print("短清单整体漏掉的金标准原子（Top5）：", missed_gold.most_common(5))

    payload = {"args": vars(args), "n": n, "total_selected": total_sel,
               "total_selected_gold": total_sel_gold, "outside": outside,
               "stats": {p: dict(v) for p, v in stat.items()},
               "path_count": dict(path_count),
               "missed_gold": missed_gold.most_common(),
               "cases": results}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    print(f"\n明细已写 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
