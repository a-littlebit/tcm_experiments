"""在 baseline 上叠加「每词保底名额」，看能否把窗口缩到 10–15。

baseline（见 `rank_baseline.py`）
--------------------------------
全量 L1-S 原子、每个关键词各算一路语义 + 一路字面、多词取 max、降序取 top_k。
不含名称档、不含分句、不含预筛池。

这个脚本只改一件事：**合成方式**。baseline 是全部原子放在一起按全局分排；这里
先让每个关键词保底 `quota` 个名额（它自己的 top-quota），剩余名额再按全局分补满。

为什么需要它
------------
各关键词的分数不在同一尺度：靠语义命中的近义词（纳差→纳呆 sem .488、
眠差→失眠 .626）只有 0.1 上下，而某个词若字面命中更顺，能到 0.2+。
混在一起排时后者会占满窗口，前者被挤到 10 名外。实测 746 个 term-top1 里
有 45 个（6.0%）如此。

用法
----
    python eval/quota_eval.py
    python eval/quota_eval.py --quotas 1 2 3 --ks 10 15 20
    python eval/quota_eval.py --w-name 0.4        # 复核名称档是否还有增量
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
from vendor.recall import _compact, _name_tier  # noqa: E402
from vendor.shortlist import _atoms, lex_scores, semantic_scores  # noqa: E402

EMBEDDER_CANDIDATES = [
    WORKSPACE / "tcm_backend" / "inference" / "artifacts" / "bge-small-zh-v1.5",
    ROOT / "model" / "bge-small-zh-v1.5",
]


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


def per_term_scores(term: str, names: list[str], repo, embedder,
                    w_name: float, w_sem: float, w_lex: float) -> dict[int, float]:
    """单个关键词对全量原子的分数。一次 embed + 一次 BM25，不切分。"""
    sem = semantic_scores(term, repo, embedder)
    lex = lex_scores(term, repo)
    compact = _compact(term)
    out = {}
    for i, name in enumerate(names):
        value = w_sem * max(0.0, sem.get(name, 0.0)) + w_lex * max(0.0, lex.get(name, 0.0))
        if w_name:
            value += w_name * _name_tier(compact, _compact(name))
        out[i] = value
    return out


def merge(per: list[dict[int, float]], top_k: int, quota: int) -> list[int]:
    """先各词保底 quota 个，再按全局分补满 top_k。"""
    glob: dict[int, float] = {}
    for scores in per:
        for i, v in scores.items():
            if v > glob.get(i, -1.0):
                glob[i] = v
    taken: list[int] = []
    seen: set[int] = set()
    for scores in per:
        for i in sorted(scores, key=lambda i: -scores[i])[:quota]:
            if i not in seen:
                seen.add(i)
                taken.append(i)
    for i, _ in sorted(glob.items(), key=lambda x: -x[1]):
        if len(taken) >= top_k:
            break
        if i not in seen:
            seen.add(i)
            taken.append(i)
    return taken[:top_k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--quotas", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 15, 20, 25, 30])
    ap.add_argument("--w-name", type=float, default=0.0, help="名称档权重，默认 0（不参与）")
    ap.add_argument("--w-sem", type=float, default=0.2)
    ap.add_argument("--w-lex", type=float, default=0.15)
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
    print(f"bundle={repo.version} L1-S={len(names)} 名称档权重={args.w_name}")

    pos = [r for r in rows if r["atoms"]]
    prepared = []
    for r in pos:
        terms = split_terms(kws[r["id"]])
        per = [per_term_scores(t, names, repo, embedder, args.w_name, args.w_sem, args.w_lex)
               for t in terms]
        prepared.append({
            "gold": {index[aname[a]] for a in r["atoms"] if aname.get(a) in index},
            "per": per, "n_terms": len(terms),
        })
    total = sum(len(p["gold"]) for p in prepared)
    print(f"正例={len(prepared)} 金标准原子={total} "
          f"平均关键词数={statistics.mean(p['n_terms'] for p in prepared):.2f}\n")

    print(f"{'配置':<16}" + "".join(f"{'@'+str(k):>9}" for k in args.ks)
          + f"{'全对@10':>10}{'MRR':>9}{'Top1':>8}")
    results = []
    for quota in args.quotas:
        hit = {k: 0 for k in args.ks}
        full10 = 0
        ranks: list[int] = []
        mrr = 0.0
        top1 = 0
        for item in prepared:
            gold = item["gold"]
            order = merge(item["per"], max(args.ks), quota)
            pos_of = {i: p + 1 for p, i in enumerate(order)}
            for g in gold:
                rk = pos_of.get(g, len(names) + 1)
                ranks.append(rk)
                mrr += 1.0 / rk
            for k in args.ks:
                win = set(order[:k])
                hit[k] += len(gold & win)
            full10 += int(gold <= set(order[:10]))
            if order and order[0] in gold:
                top1 += 1
        tag = f"quota={quota}"
        print(f"{tag:<16}" + "".join(f"{hit[k]/total:>9.4f}" for k in args.ks)
              + f"{full10/len(prepared):>10.1%}{mrr/total:>9.4f}{top1/len(prepared):>8.1%}")
        results.append({
            "quota": quota,
            "recall": {k: hit[k] / total for k in args.ks},
            "full_rate_at10": full10 / len(prepared),
            "mrr": mrr / total, "top1": top1 / len(prepared),
        })

    best10 = max(results, key=lambda x: x["recall"][10])
    base = next(r for r in results if r["quota"] == 0)
    print(f"\n@10 最优 quota={best10['quota']}  {best10['recall'][10]:.4f}"
          f"（baseline {base['recall'][10]:.4f}，+{(best10['recall'][10]-base['recall'][10])*100:.2f}pp）")

    if args.out:
        args.out.write_text(json.dumps({"bundle": repo.version, "w_name": args.w_name,
                                        "results": results}, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print("明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
