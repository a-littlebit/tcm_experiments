"""召回 baseline：修掉逻辑 bug 后的最小实现。

这个脚本是**新的起点**，不是优化。它只做一件正确的事：

    患者原话 → Agent 写的关键词 → 每个关键词各算一路语义、一路字面
    → 合成一个分数 → 降序取 top_k

## 修掉了什么

`rank_candidates` 原实现（快照 `eval/vendor/recall.py`）有三个不合逻辑的地方：

1. **短词还在走分句路径**。它调 `build_shortlist(term)`，而后者内部对 term 做
   `_clauses` 切分再取「分句语义 top5」。`split_terms` 已按工具约定（空格/逗号）
   切开，实测 815 个关键词里 815 个都只切成 1 段——这一段纯属空转。
2. **同一个 term 被 embed 三次**：分句一次、整句一次、`semantic_scores(term)` 再一次，
   后两次 query 完全相同。
3. **名称档把候选硬分成三层**。`0.4*tier` 中 `tier∈{0,1,2}`，而 `0.4×2 = 0.8`
   大于 `0.4+0.2+0.15 = 0.75`，所以 tier=2 永远压在 tier=1 之上、tier=1 永远压在
   tier=0 之上，实际是**过滤**而非加权。名称档触发精度只有 66.3%（见
   `RANKING_REPORT.md`），信号分布不可控，因此 baseline 不含它。

## baseline 的定义

- 候选：**全部 L1-S 原子**（当前 70 个），不做预筛
- 每个关键词：一次 `embed_query` + 一次 BM25（复用原子侧索引，不重算）
- 合成：多关键词取 **max**（一个原子里被任一关键词命中就算命中）
- 权重：语义 : 字面 = 4 : 3（沿用原实现的 0.2 : 0.15 比例；绝对大小不影响排序）
- 排序：降序取 `top_k`

不含：名称档、分句、修饰原子常驻、预筛池。

## 用法

    python eval/rank_baseline.py
    python eval/rank_baseline.py --sems 0.5 --lexs 0.5   # 换比例看敏感性
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor import BundleAtoms, split_terms  # noqa: E402
from vendor.onnx_embed import OnnxEmbeddings  # noqa: E402
from vendor.shortlist import _atoms, lex_scores, semantic_scores  # noqa: E402

EMBEDDER_CANDIDATES = [
    WORKSPACE / "tcm_backend" / "inference" / "artifacts" / "bge-small-zh-v1.5",
    ROOT / "model" / "bge-small-zh-v1.5",
]
KS = (10, 15, 20, 25, 30)


def latest_bundle() -> Path:
    cands = sorted(p for p in (ROOT / "dist").glob("bundle-*") if p.is_dir())
    if not cands:
        raise SystemExit("dist/ 下没有 bundle-*")
    return cands[-1]


def resolve_embedder(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    for p in EMBEDDER_CANDIDATES:
        if p.is_dir():
            return p
    raise SystemExit("找不到 ONNX 模型，用 --embedder 指定")


def score_atoms(query: str, names: list[str], repo, embedder,
                w_sem: float, w_lex: float) -> list[float]:
    """一个查询串对全部原子的分数（多关键词取 max）。

    每个关键词只做一次 embed 和一次 BM25，不做任何切分。
    """
    total = [0.0] * len(names)
    for term in split_terms(query) or [query]:
        sem = semantic_scores(term, repo, embedder)
        lex = lex_scores(term, repo)
        for i, name in enumerate(names):
            value = w_sem * max(0.0, sem.get(name, 0.0)) + w_lex * max(0.0, lex.get(name, 0.0))
            if value > total[i]:
                total[i] = value
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--sems", type=float, nargs="+", default=[0.2])
    ap.add_argument("--lexs", type=float, nargs="+", default=[0.15])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / "eval" / "atom_extracting" / "labeled_all_v2.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    kws = {}
    for line in (ROOT / "eval" / "atom_kw_v2.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            kws[o["id"]] = o["query"]

    repo = BundleAtoms(args.bundle or latest_bundle())
    embedder = OnnxEmbeddings(resolve_embedder(args.embedder))
    atoms = _atoms(repo)
    names = [a["name"] for a in atoms]
    index = {n: i for i, n in enumerate(names)}
    aname = {aid: r["name"] for aid, r in repo.atoms().items()}
    pos = [r for r in rows if r["atoms"]]
    total_gold = sum(len(r["atoms"]) for r in pos)

    print(f"bundle={repo.version}  L1-S 原子={len(names)}  正例={len(pos)}  金标准原子={total_gold}")
    print("候选范围=全量（无预筛）  信号=语义+BM25  无名称档  无分句\n")

    results = []
    for w_sem in args.sems:
        for w_lex in args.lexs:
            hit = {k: 0 for k in KS}
            full = {k: 0 for k in KS}
            ranks: list[int] = []
            mrr = 0.0
            top1 = 0
            for row in pos:
                gold = {index[aname[a]] for a in row["atoms"] if aname.get(a) in index}
                scores = score_atoms(kws[row["id"]], names, repo, embedder, w_sem, w_lex)
                order = sorted(range(len(names)), key=lambda i: -scores[i])
                pos_of = {i: p + 1 for p, i in enumerate(order)}
                for g in gold:
                    rk = pos_of.get(g, len(names) + 1)
                    ranks.append(rk)
                    mrr += 1.0 / rk
                for k in KS:
                    win = set(order[:k])
                    hit[k] += len(gold & win)
                    full[k] += int(gold <= win)
                if order and order[0] in gold:
                    top1 += 1
            tag = f"sem={w_sem} lex={w_lex}"
            print(f"[{tag}]")
            print("  " + "  ".join(f"@{k} {hit[k]/total_gold:.4f}" for k in KS))
            print("  " + "  ".join(f"全对@{k} {full[k]/len(pos):.1%}" for k in KS))
            print(f"  平均排名 {statistics.mean(ranks):.2f}  MRR {mrr/total_gold:.4f}  "
                  f"Top-1 {top1/len(pos):.1%}")
            results.append({
                "w_sem": w_sem, "w_lex": w_lex,
                "recall": {k: hit[k] / total_gold for k in KS},
                "full_rate": {k: full[k] / len(pos) for k in KS},
                "mean_rank": statistics.mean(ranks), "mrr": mrr / total_gold,
                "top1": top1 / len(pos), "n": len(pos), "gold": total_gold,
            })

    if args.out:
        args.out.write_text(json.dumps({"bundle": repo.version, "results": results},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
