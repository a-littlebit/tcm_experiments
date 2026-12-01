"""排序权重与窗口的网格搜索：在不加窗口的前提下提升召回。

背景
----
线上 `rank_candidates` 的候选池来自 `build_shortlist` 的三路并集（实测中位 32 个），
排序只在这个池子里做。于是有两个后果：

1. 池子外的原子即使 BM25 / 语义满分也不参与排序；
2. 池子只有 32 个，`top_k=20` 等于砍掉池内 12 个，再往上加窗口很快饱和。

而池子的三路构造是为**长句**设计的（分句语义 top5 + 整句语义 top10）。线上传的是
Agent 写的短关键词，`_clauses(term)` 实测 815/815 都只有一段——同一段文本被 embed
两次再取并集，等于白算一次。

本脚本换成「每个关键词对全量原子各算一路语义与字面，加权后综合排序」，做：

- **打分范围**：`pool`（现行，预筛池）vs `full`（全量 L1-S 70 个）
- **权重**：名称档 / 语义 / BM25 三档网格
- **窗口**：10 / 15 / 20 / 25 / 30

只读，不改仓库代码。

用法
----
    python eval/weight_sweep.py                    # 全网格
    python eval/weight_sweep.py --range pool full  # 只比打分范围
"""

from __future__ import annotations

import argparse
import itertools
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
K_VALUES = [10, 15, 20, 25, 30]


def latest_bundle() -> Path:
    candidates = sorted(p for p in (ROOT / "dist").glob("bundle-*") if p.is_dir())
    if not candidates:
        raise SystemExit("dist/ 下没有 bundle-*，用 --bundle 指定")
    return candidates[-1]


def resolve_embedder(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    for path in EMBEDDER_CANDIDATES:
        if path.is_dir():
            return path
    raise SystemExit("找不到 ONNX 嵌入模型，用 --embedder 指定")


def prepare(rows: list[dict], repo, embedder, tier_mode: str = "original") -> list[dict]:
    """把每例的 term 级语义/字面分算一次，缓存下来。

    权重变化只影响加权与排序，不影响这些原始分，所以只算一次。

    ``tier_mode``:
      - ``original``：0/1/2 三档（现行，tier=1 是「字按序出现」）
      - ``strict``：tier=1 归零，只保留「名称互相包含」这一档
      - ``none``：完全不用名称档，纯语义 + 字面
    """
    atoms = _atoms(repo)
    names = [a["name"] for a in atoms]
    index = {a["name"]: i for i, a in enumerate(atoms)}
    name_set = set(names)

    prepared = []
    for row in rows:
        if not row["atoms"]:
            continue
        query = row["_query"]
        terms = split_terms(query) or [query]
        sem: dict[int, float] = {}
        lex: dict[int, float] = {}
        tiers: dict[int, int] = {}
        pool: set[int] = set()
        for term in terms:
            compact = _compact(term)
            for name, value in semantic_scores(term, repo, embedder).items():
                i = index.get(name)
                if i is not None and value > sem.get(i, -1.0):
                    sem[i] = value
            for name, value in lex_scores(term, repo).items():
                i = index.get(name)
                if i is not None and value > lex.get(i, -1.0):
                    lex[i] = value
            for i, name in enumerate(names):
                tier = _name_tier(compact, _compact(name))
                if tier > tiers.get(i, -1):
                    tiers[i] = tier
            for name in build_shortlist(term, repo, embedder):
                i = index.get(name)
                if i is not None:
                    pool.add(i)

        if tier_mode == "strict":
            tiers = {i: (2 if t == 2 else 0) for i, t in tiers.items()}
        elif tier_mode == "none":
            tiers = {}

        prepared.append({
            "id": row["id"],
            "gold": {index[n] for n in row["_gold_names_list"] if n in name_set},
            "sem": sem, "lex": lex, "tiers": tiers, "pool": pool,
            "n_atoms": len(names),
        })
    return prepared


def score_all(item: dict, scope: str, w_name: float, w_sem: float, w_lex: float) -> list[tuple[float, int]]:
    """对可选原子加权打分并降序。"""
    candidates = item["pool"] if scope == "pool" else range(item["n_atoms"])
    scored = []
    for i in candidates:
        value = (w_name * item["tiers"].get(i, 0)
                 + w_sem * max(0.0, item["sem"].get(i, 0.0))
                 + w_lex * item["lex"].get(i, 0.0))
        scored.append((min(1.0, value), i))
    scored.sort(key=lambda x: -x[0])
    return scored


def evaluate(prepared: list[dict], scope: str, w_name: float, w_sem: float, w_lex: float,
             ks: list[int]) -> dict:
    """一次打分同时算出所有 k 的指标，避免重复排序。"""
    hit = {k: 0 for k in ks}
    full = {k: 0 for k in ks}
    total = 0
    for item in prepared:
        ranked = score_all(item, scope, w_name, w_sem, w_lex)
        gold = item["gold"]
        total += len(gold)
        for k in ks:
            got = {i for _, i in ranked[:k]}
            hit[k] += len(gold & got)
            full[k] += int(gold <= got)
    return {
        "scope": scope, "w_name": w_name, "w_sem": w_sem, "w_lex": w_lex,
        "gold": total, "n": len(prepared),
        "recall": {k: hit[k] / total if total else 0.0 for k in ks},
        "full_rate": {k: full[k] / len(prepared) if prepared else 0.0 for k in ks},
    }


def baseline(prepared_ids: set[str], rows: list[dict], repo, embedder, ks: list[int]) -> dict:
    """现行实现（预筛池 + 0.4/0.2/0.15）作为对照。"""
    by_name = {rec["name"]: aid for aid, rec in repo.atoms().items()}
    atom_ids = [aid for aid in by_name.values() if aid.startswith("L1-S")]
    pos = [r for r in rows if r["atoms"]]
    hit = {k: 0 for k in ks}
    full = {k: 0 for k in ks}
    total = 0
    for row in pos:
        gold = set(row["atoms"])
        total += len(gold)
        ranked = rank_candidates(row["_query"], repo, embedder, max(ks))
        got = [x["atom_id"] for x in ranked]
        for k in ks:
            win = set(got[:k])
            hit[k] += len(gold & win)
            full[k] += int(gold <= win)
    return {"scope": "baseline", "recall": {k: hit[k] / total for k in ks},
            "full_rate": {k: full[k] / len(pos) for k in ks}, "n": len(pos), "gold": total}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--range", nargs="+", default=["pool", "full"], choices=["pool", "full"])
    ap.add_argument("--names", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3, 0.4])
    ap.add_argument("--sems", nargs="+", type=float, default=[0.2, 0.3, 0.4])
    ap.add_argument("--lexs", nargs="+", type=float, default=[0.1, 0.15, 0.2])
    ap.add_argument("--tier-modes", nargs="+", default=["original", "strict", "none"],
                    choices=["original", "strict", "none"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / "eval" / "atom_extracting" / "labeled_all_v2.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    kws = {}
    for line in (ROOT / "eval" / "atom_kw_v2.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            kws[obj["id"]] = obj["query"]

    repo = BundleAtoms(args.bundle or latest_bundle())
    embedder = OnnxEmbeddings(resolve_embedder(args.embedder))
    atom_names = {aid: rec["name"] for aid, rec in repo.atoms().items()}
    for row in rows:
        row["_query"] = kws[row["id"]]
        row["_gold_names_list"] = [atom_names[a] for a in row["atoms"] if a in atom_names]

    print(f"bundle={repo.version} 例数={len(rows)}")
    base = baseline(set(), rows, repo, embedder, K_VALUES)

    prepared_cache = {}
    results = []
    for mode in args.tier_modes:
        prepared = prepare(rows, repo, embedder, tier_mode=mode)
        prepared_cache[mode] = prepared
        print(f"预计算完成 tier_mode={mode}：{len(prepared)} 例")
        for scope in args.range:
            for w_name, w_sem, w_lex in itertools.product(args.names, args.sems, args.lexs):
                if mode == "none" and w_name:
                    continue          # 无名称档时名称权重无意义
                r = evaluate(prepared, scope, w_name, w_sem, w_lex, K_VALUES)
                r["tier_mode"] = mode
                results.append(r)

    def line(tag: str, r: dict) -> str:
        cells = " ".join(f"{r['recall'][k]:.4f}" for k in K_VALUES)
        return f"{tag:<28} {cells}"

    header = "配置".ljust(28) + " " + " ".join(f"@{k:<6}" for k in K_VALUES)
    print("\n" + header)
    print(line("baseline 0.4/0.2/0.15", base))
    for r in sorted(results, key=lambda x: -x["recall"][20]):
        tag = f"{r['tier_mode'][:3]}/{r['scope'][:4]}/{r['w_name']:.2f}/{r['w_sem']:.2f}/{r['w_lex']:.2f}"
        print(line(tag, r))

    def show(tag: str, r: dict) -> None:
        print(f"{tag}最优：{r['tier_mode']}/{r['scope']} "
              f"{r['w_name']:.2f}/{r['w_sem']:.2f}/{r['w_lex']:.2f}  "
              + "  ".join(f"@{k}={r['recall'][k]:.4f}" for k in K_VALUES))

    for k in K_VALUES:
        show(f"@{k:<3}", max(results, key=lambda x: (x["recall"][k], x["full_rate"][k])))
    print("baseline    : " + "  ".join(f"@{k}={base['recall'][k]:.4f}" for k in K_VALUES))

    if args.out:
        payload = {"bundle": repo.version, "baseline": base, "results": results}
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
