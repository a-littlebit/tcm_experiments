"""RRF 融合：用排名代替分数，绕开「尺度不可比」。

问题
----
加权求和有两个尺度问题：

1. **跨信号**：语义是余弦 0–1，BM25 归一成 `bm25/(bm25+5)` 是经验压缩，
   两者量纲不同，`0.2*语义 + 0.15*BM25` 的系数没有物理意义。
2. **跨关键词**：某个词若字面顺，单原子能到 0.2+；靠语义命中的近义词
   （纳差→纳呆 sem .488）只有 0.1 上下。混排时前者占满窗口。

RRF（Reciprocal Rank Fusion）只用**名次**：

    score(d) = Σ_i w_i / (k + rank_i(d))

对名次做倒数求和，任何单调变换都不影响结果，尺度问题自然消失。

两个变体
--------
- ``flat``：每个 (关键词 × 信号) 各出一个排名，全部参与融合（最彻底）
- ``term``：关键词内部先把语义与字面按名次融合，再跨关键词融合（两层）

``k`` 越小，头部名次差异越大；对 70 个原子这种小库，`k=60`（文献默认）
会把分数压得过于接近，所以 k 也要扫。

用法
----
    python eval/rrf_eval.py
    python eval/rrf_eval.py --ks-rrf 1 5 10 20 60
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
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


def ranking_of(scores: dict[int, float]) -> list[int]:
    """按分数降序给出原子下标序列（名次从 1 开始）。"""
    return sorted(scores, key=lambda i: -scores[i])


def rrf_flat(per_term: list[tuple[dict[int, float], dict[int, float]]],
             k: int, w_sem: float, w_lex: float) -> list[int]:
    """每个 (关键词 × 信号) 一个排名，全部参与倒数排名融合。"""
    score: dict[int, float] = defaultdict(float)
    for sem, lex in per_term:
        for rank, i in enumerate(ranking_of(sem), 1):
            score[i] += w_sem / (k + rank)
        for rank, i in enumerate(ranking_of(lex), 1):
            score[i] += w_lex / (k + rank)
    return sorted(score, key=lambda i: -score[i])


def rrf_term(per_term: list[tuple[dict[int, float], dict[int, float]]],
             k: int, w_sem: float, w_lex: float) -> list[int]:
    """关键词内部先融合两个信号，再跨关键词融合（同样用倒数排名）。"""
    score: dict[int, float] = defaultdict(float)
    for sem, lex in per_term:
        inner: dict[int, float] = defaultdict(float)
        for rank, i in enumerate(ranking_of(sem), 1):
            inner[i] += w_sem / (k + rank)
        for rank, i in enumerate(ranking_of(lex), 1):
            inner[i] += w_lex / (k + rank)
        for rank, i in enumerate(ranking_of(dict(inner)), 1):
            score[i] += 1.0 / (k + rank)
    return sorted(score, key=lambda i: -score[i])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--ks-rrf", nargs="+", type=float, default=[0, 0.5, 1, 2, 5, 60])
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
    print(f"bundle={repo.version} L1-S={len(names)}")

    pos = [r for r in rows if r["atoms"]]
    prepared = []
    for r in pos:
        terms = split_terms(kws[r["id"]])
        per = []
        for t in terms:
            sem = semantic_scores(t, repo, embedder)
            lex = lex_scores(t, repo)
            per.append(({index[n]: v for n, v in sem.items() if n in index},
                        {index[n]: v for n, v in lex.items() if n in index}))
        prepared.append({
            "gold": {index[aname[a]] for a in r["atoms"] if aname.get(a) in index},
            "per": per,
        })
    total = sum(len(p["gold"]) for p in prepared)
    print(f"正例={len(prepared)} 金标准原子={total}\n")

    # baseline（加权求和，无名称档）
    base_hit = {k: 0 for k in KS}
    base_mrr = 0.0
    for item in prepared:
        acc: dict[int, float] = defaultdict(float)
        for sem, lex in item["per"]:
            for i in set(sem) | set(lex):
                acc[i] = max(acc[i], 0.2 * sem.get(i, 0.0) + 0.15 * lex.get(i, 0.0))
        order = sorted(acc, key=lambda i: -acc[i])
        pos_of = {i: p + 1 for p, i in enumerate(order)}
        for g in item["gold"]:
            base_mrr += 1.0 / pos_of.get(g, len(names) + 1)
        for k in KS:
            base_hit[k] += len(item["gold"] & set(order[:k]))
    print(f"{'配置':<22}" + "".join(f"{'@'+str(k):>9}" for k in KS) + f"{'MRR':>9}")
    print(f"{'baseline 加权求和':<22}"
          + "".join(f"{base_hit[k]/total:>9.4f}" for k in KS) + f"{base_mrr/total:>9.4f}")

    results = []
    for name, fn in (("rrf-flat", rrf_flat), ("rrf-term", rrf_term)):
        for k in args.ks_rrf:
            for w_sem, w_lex, wt in ((3.0, 1.0, "3:1"), (2.5, 1.0, "2.5:1"), (2.0, 1.0, "2:1"),
                                     (1.5, 1.0, "1.5:1"), (1.0, 1.0, "1:1"),
                                     (1.0, 0.0, "只语义"), (0.0, 1.0, "只BM25")):
                hit = {kk: 0 for kk in KS}
                mrr = 0.0
                for item in prepared:
                    order = fn(item["per"], k, w_sem, w_lex)
                    pos_of = {i: p + 1 for p, i in enumerate(order)}
                    for g in item["gold"]:
                        mrr += 1.0 / pos_of.get(g, len(names) + 1)
                    for kk in KS:
                        hit[kk] += len(item["gold"] & set(order[:kk]))
                tag = f"{name} k={k:g} {wt}"
                print(f"{tag:<22}" + "".join(f"{hit[kk]/total:>9.4f}" for kk in KS)
                      + f"{mrr/total:>9.4f}")
                results.append({
                    "method": name, "k": k, "w_sem": w_sem, "w_lex": w_lex,
                    "recall": {kk: hit[kk] / total for kk in KS}, "mrr": mrr / total,
                })

    best = max(results, key=lambda x: x["recall"][10])
    print(f"\n@10 最优：{best['method']} k={best['k']} "
          f"sem={best['w_sem']} lex={best['w_lex']}  @10={best['recall'][10]:.4f}"
          f"（baseline {base_hit[10]/total:.4f}）")

    if args.out:
        args.out.write_text(json.dumps({"bundle": repo.version, "results": results},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
        print("明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
