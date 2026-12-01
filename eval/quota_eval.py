"""每词保底名额：修「各 term 分数尺度不可比」导致的窗口垄断。

问题
----
现行做法是各关键词各自打分，取 `max` 合成一个全局分再排序。但各 term 的分数
不在同一尺度上：

- 名称档命中的词，单个原子就拿 0.4 起；
- 纯语义召回的近义词（纳差→纳呆 sem .488、眠差→失眠 sem .626），乘 0.2 只有 0.10。

实测：`纳差→纳呆`、`眠差→失眠`、`善太息→善叹息`、`情志诱发→情志不畅加重`
这四个词单独查时目标原子都排第 1，但合成全局分后掉出 top10——被别的词的
名称档候选挤掉了。746 个 term-top1 里有 45 个（6.0%）如此。

做法
----
每个关键词先保底 `quota` 个名额（默认 1，即该词自己的 top1），去重后剩余名额
再按全局分补满 `top_k`。这样任何一个关键词的「最强候选」都不会因为其它词
分数高而被整段挤掉。

用法
----
    python eval/quota_eval.py
    python eval/quota_eval.py --quotas 1 2 3 --ks 10 15 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor import BundleAtoms, build_shortlist, rank_candidates, split_terms  # noqa: E402
from vendor.onnx_embed import OnnxEmbeddings  # noqa: E402
from vendor.recall import _compact, _name_tier  # noqa: E402
from vendor.shortlist import _atoms, lex_scores, semantic_scores  # noqa: E402

EMBEDDER_CANDIDATES = [
    WORKSPACE / "tcm_backend" / "inference" / "artifacts" / "bge-small-zh-v1.5",
    ROOT / "model" / "bge-small-zh-v1.5",
]
W = (0.4, 0.2, 0.15)   # 现行权重，保持不变，只改「怎么合成」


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


def per_term_scores(term: str, names: list[str], repo, embedder) -> dict[int, float]:
    """单个关键词对全量原子的加权分。"""
    sem = semantic_scores(term, repo, embedder)
    lex = lex_scores(term, repo)
    compact = _compact(term)
    out = {}
    for i, name in enumerate(names):
        out[i] = (W[0] * _name_tier(compact, _compact(name))
                  + W[1] * max(0.0, sem.get(name, 0.0))
                  + W[2] * max(0.0, lex.get(name, 0.0)))
    return out


def build_ranked(per: list[dict[int, float]], top_k: int, quota: int,
                 scope_pool: set[int] | None) -> list[int]:
    """先各词保底，再按全局分补满。

    ``scope_pool`` 非空时只在预筛池内选（对应现行实现的候选范围）。
    """
    allowed = scope_pool if scope_pool is not None else None
    glob: dict[int, float] = {}
    for scores in per:
        for i, v in scores.items():
            if allowed is not None and i not in allowed:
                continue
            if v > glob.get(i, -1.0):
                glob[i] = v
    if not glob:
        return []
    taken: list[int] = []
    seen: set[int] = set()
    for scores in per:
        own = sorted((i for i in scores if allowed is None or i in allowed),
                     key=lambda i: -scores[i])[:quota]
        for i in own:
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
        per = [per_term_scores(t, names, repo, embedder) for t in terms]
        pool: set[int] = set()
        for t in terms:
            for n in build_shortlist(t, repo, embedder):
                if n in index:
                    pool.add(index[n])
        prepared.append({
            "gold": {index[aname[a]] for a in r["atoms"] if aname.get(a) in index},
            "per": per, "pool": pool,
        })
    print(f"预计算完成：{len(prepared)} 例")

    # 对照：现行实现
    print(f"\n{'配置':<26}" + "".join(f"{'@'+str(k):>9}" for k in args.ks))
    base_hit = {k: 0 for k in args.ks}
    base_full = {k: 0 for k in args.ks}
    total = 0
    for r, item in zip(pos, prepared):
        gold = item["gold"]
        total += len(gold)
        got = [x["atom_id"] for x in rank_candidates(kws[r["id"]], repo, embedder, max(args.ks))]
        got_idx = [index[aname[g]] for g in got if aname.get(g) in index]
        for k in args.ks:
            win = set(got_idx[:k])
            base_hit[k] += len(gold & win)
            base_full[k] += int(gold <= win)
    print(f"{'现行 0.4/0.2/0.15':<26}"
          + "".join(f"{base_hit[k]/total:>9.4f}" for k in args.ks))

    results = []
    for scope in ("full", "pool"):
        for quota in args.quotas:
            hit = {k: 0 for k in args.ks}
            full = {k: 0 for k in args.ks}
            for item in prepared:
                gold = item["gold"]
                pool = item["pool"] if scope == "pool" else None
                for k in args.ks:
                    win = set(build_ranked(item["per"], k, quota, pool))
                    hit[k] += len(gold & win)
                    full[k] += int(gold <= win)
            tag = f"{scope} quota={quota}"
            print(f"{tag:<26}" + "".join(f"{hit[k]/total:>9.4f}" for k in args.ks))
            results.append({"scope": scope, "quota": quota,
                            "recall": {k: hit[k] / total for k in args.ks},
                            "full_rate": {k: full[k] / len(prepared) for k in args.ks}})

    best = max(results, key=lambda x: x["recall"][10])
    print(f"\n@10 最优：{best['scope']} quota={best['quota']}  "
          f"@10={best['recall'][10]:.4f}（现行 {base_hit[10]/total:.4f}）")
    bestf = max(results, key=lambda x: x["full_rate"][10])
    print(f"@10 全对率最优：{bestf['scope']} quota={bestf['quota']}  "
          f"{bestf['full_rate'][10]:.1%}（现行 {base_full[10]/len(prepared):.1%}）")
    b20 = max(results, key=lambda x: x["recall"][20])
    print(f"@20 最优：{b20['scope']} quota={b20['quota']}  "
          f"@20={b20['recall'][20]:.4f}（现行 {base_hit[20]/total:.4f}）")

    if args.out:
        args.out.write_text(json.dumps({"bundle": repo.version, "results": results},
                                       ensure_ascii=False, indent=2), encoding="utf-8")
        print("明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
