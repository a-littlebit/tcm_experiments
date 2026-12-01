"""线上召回路径的还原评测：查询构造对召回的影响。

和 `atom_eval.py` 的区别
------------------------
`atom_eval.py` 测的是「原句 → 归一 → 辨证」的端到端结果，查询永远是患者原句。
线上 `recall_atoms` 不是这样：Agent 先**自己写检索关键词**（空格分隔），
工具再按词切分、逐词走短清单、并集后按 ``0.4*名称档 + 0.2*语义 + 0.15*BM25``
重排、取前 ``top_k``（默认 20）交给模型。

本脚本用 `eval/vendor/` 里的**副本**跑线上召回（不 import 推理仓，见该目录
README 的出处与同步方式），只替换「查询从哪来」，用来回答：

    患者原句 → Agent 写的关键词，这一步损失了多少可召回性？

三种查询形态（同一批病例、同一个召回器）
----------------------------------------
- ``raw``   原句直喂：等于旧实验的查询构造，作为对照
- ``kw``    LLM 只读原句写关键词：线上真实形态
- ``gold``  金标准原子名直喂：查询完美时的上界（测召回器本身）

两个统计口径（不能混为一谈）
----------------------------
- ``pool``  所有关键词的短清单并集（修饰原子常驻在内），对应旧实验报的「覆盖率」
- ``top20`` 加权排序后前 20 个窗口，对应 Agent 真正看到的东西

``top20`` 一定低于 ``pool``，两个数直接比会误判成「退化了」。

依赖
----
    pip install numpy onnxruntime tokenizers

模型文件是资产不是代码：默认依次找
``tcm_backend/inference/artifacts/bge-small-zh-v1.5`` 与
``tcm_experiments/model/bge-small-zh-v1.5``，都没有就用 ``--embedder`` 指定。
发布包用 ``--bundle``，默认取最近一次 ``dist/bundle-*``。

用法
----
    python eval/atom_recall_online.py --mode raw
    python eval/atom_recall_online.py --mode gold
    python eval/atom_recall_online.py --mode kw --keywords eval/atom_kw_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
CASES = ROOT / "eval" / "atom_extracting" / "labeled_all_v2.jsonl"

# 模型与发布包都是资产，允许从外面来；默认位置只覆盖本机已有布局。
EMBEDDER_CANDIDATES = [
    WORKSPACE / "tcm_backend" / "inference" / "artifacts" / "bge-small-zh-v1.5",
    ROOT / "model" / "bge-small-zh-v1.5",
]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor import BundleAtoms, build_shortlist, describe, rank_candidates, split_terms  # noqa: E402
from vendor.onnx_embed import OnnxEmbeddings  # noqa: E402


def latest_bundle() -> Path:
    """取版本号最大的发布包，避免默认指向某个写死的日期。"""
    dist = ROOT / "dist"
    candidates = sorted(p for p in dist.glob("bundle-*") if p.is_dir())
    if not candidates:
        raise SystemExit(f"{dist} 下没有 bundle-*，用 --bundle 指定")
    return candidates[-1]


def resolve_embedder(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    for path in EMBEDDER_CANDIDATES:
        if path.is_dir():
            return path
    raise SystemExit(
        "找不到 ONNX 嵌入模型，用 --embedder 指定（见文件头「依赖」一节）"
    )


def load_rows(path: Path = CASES) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def queries_for(mode: str, row: dict, keywords: dict[str, str]) -> str:
    """本轮的查询串。"""
    if mode == "raw":
        return row["text"]
    if mode == "gold":
        return row["_gold_names"]
    if mode == "kw":
        query = (keywords.get(row["id"]) or "").strip()
        if not query:
            raise SystemExit(f"{row['id']} 缺关键词，检查 --keywords 文件")
        return query
    raise SystemExit(f"未知 mode: {mode}")


def measure(query: str, repo, embedder, top_k: int) -> tuple[set[str], set[str]]:
    """返回 (并集池 atom_ids, top_k 窗口 atom_ids)。"""
    by_name = {rec["name"]: aid for aid, rec in repo.atoms().items()}
    pool: set[str] = set()
    for term in split_terms(query) or [query]:
        for name in build_shortlist(term, repo, embedder):
            aid = by_name.get(name)
            if aid:
                pool.add(aid)
    window = {row["atom_id"] for row in rank_candidates(query, repo, embedder, top_k)}
    return pool, window


def sweep(rows: list[dict], mode: str, keywords: dict[str, str], repo, embedder,
          k_values: list[int]) -> list[dict]:
    """top_k 敏感性：池子只算一次，窗口按 k 重算。

    回答的是「窗口该开多大」——截断损失和查询构造损失是两回事，前者可以靠
    放宽 top_k 换，后者只能靠改查询或改索引。
    """
    by_name = {rec["name"]: aid for aid, rec in repo.atoms().items()}
    pos = [r for r in rows if r["atoms"]]
    prepared = []
    for row in pos:
        query = queries_for(mode, row, keywords)
        pool: set[str] = set()
        for term in split_terms(query) or [query]:
            for name in build_shortlist(term, repo, embedder):
                aid = by_name.get(name)
                if aid:
                    pool.add(aid)
        prepared.append((set(row["atoms"]), query, pool))

    out = []
    for k in k_values:
        hit = tot = full = 0
        for gold, query, _pool in prepared:
            window = {x["atom_id"] for x in rank_candidates(query, repo, embedder, k)}
            hit += len(gold & window)
            tot += len(gold)
            full += int(gold <= window)
        out.append({"top_k": k, "hit": hit, "gold": tot, "full": full,
                    "n": len(prepared),
                    "recall": hit / tot if tot else 0.0,
                    "full_rate": full / len(prepared) if prepared else 0.0})
    return out


def evaluate(rows: list[dict], mode: str, keywords: dict[str, str], repo, embedder,
             top_k: int) -> dict:
    """按正例/负例分开统计；负例看误召，不进召回率分母。"""
    pos = [r for r in rows if r["atoms"]]
    neg = [r for r in rows if not r["atoms"]]

    buckets: dict[str, dict] = {}
    details: list[dict] = []
    for row in pos:
        gold = set(row["atoms"])
        query = queries_for(mode, row, keywords)
        pool, window = measure(query, repo, embedder, top_k)
        hit_pool = len(gold & pool)
        hit_window = len(gold & window)
        split = row.get("split") or "all"
        for key in ("all", split):
            b = buckets.setdefault(key, {
                "n": 0, "gold": 0, "pool": 0, "window": 0,
                "full_pool": 0, "full_window": 0,
            })
            b["n"] += 1
            b["gold"] += len(gold)
            b["pool"] += hit_pool
            b["window"] += hit_window
            b["full_pool"] += int(hit_pool == len(gold))
            b["full_window"] += int(hit_window == len(gold))
        details.append({
            "id": row["id"], "split": row.get("split"), "text": row["text"],
            "query": query, "gold": sorted(gold),
            "pool_hit": hit_pool, "window_hit": hit_window,
            "pool_miss": sorted(gold - pool), "window_miss": sorted(gold - window),
        })

    neg_rows = []
    for row in neg:
        query = queries_for(mode, row, keywords)
        _, window = measure(query, repo, embedder, top_k)
        neg_rows.append({"id": row["id"], "text": row["text"], "query": query,
                         "window": len(window)})

    for b in buckets.values():
        b["recall_pool"] = b["pool"] / b["gold"] if b["gold"] else 0.0
        b["recall_window"] = b["window"] / b["gold"] if b["gold"] else 0.0
        b["full_pool_rate"] = b["full_pool"] / b["n"] if b["n"] else 0.0
        b["full_window_rate"] = b["full_window"] / b["n"] if b["n"] else 0.0

    return {"mode": mode, "top_k": top_k, "buckets": buckets,
            "neg": neg_rows, "details": details}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["raw", "kw", "gold"])
    ap.add_argument("--keywords", type=Path, help="kw 模式的关键词文件（每行 {id, query}）")
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--sweep", help="只跑 top_k 敏感性，如 10,20,30,40,50")
    ap.add_argument("--out", type=Path, help="把逐例明细写成 JSON")
    args = ap.parse_args()

    rows = load_rows()
    bundle = args.bundle or latest_bundle()
    repo = BundleAtoms(bundle)
    embedder = OnnxEmbeddings(resolve_embedder(args.embedder))
    print(describe(repo))

    atom_names = {aid: rec["name"] for aid, rec in repo.atoms().items()}
    for row in rows:
        row["_gold_names"] = " ".join(atom_names[a] for a in row["atoms"] if a in atom_names)

    keywords: dict[str, str] = {}
    if args.mode == "kw":
        if not args.keywords:
            raise SystemExit("kw 模式需要 --keywords")
        keywords = {
            item["id"]: item["query"]
            for item in (json.loads(l) for l in args.keywords.read_text(encoding="utf-8").splitlines() if l.strip())
        }

    result = evaluate(rows, args.mode, keywords, repo, embedder, args.top_k)
    result["bundle"] = repo.version
    result["bundle_dir"] = str(bundle)

    if args.sweep:
        ks = [int(x) for x in args.sweep.split(",") if x.strip()]
        table = sweep(rows, args.mode, keywords, repo, embedder, ks)
        print(f"[{args.mode}/sweep] 窗口大小敏感性（池子固定，只改截断）")
        print(f"{'top_k':>6} {'命中':>10} {'recall':>8}  全对例")
        for row in table:
            print(f"{row['top_k']:>6} {row['hit']:>5}/{row['gold']:<4} {row['recall']:>8.4f}"
                  f"  {row['full']}/{row['n']} ({row['full_rate']:.1%})")
        result["sweep"] = table
        if args.out:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print("明细已写入", args.out)
        return 0

    for key in ("all", "dev", "holdout"):
        b = result["buckets"].get(key)
        if not b:
            continue
        print(f"[{result['mode']}/{key}] n={b['n']} gold={b['gold']}")
        print(f"  pool    {b['pool']:4d}/{b['gold']}  recall={b['recall_pool']:.4f}"
              f"  全对 {b['full_pool']}/{b['n']} ({b['full_pool_rate']:.1%})")
        print(f"  top{result['top_k']:<3d} {b['window']:4d}/{b['gold']}  recall={b['recall_window']:.4f}"
              f"  全对 {b['full_window']}/{b['n']} ({b['full_window_rate']:.1%})")

    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("明细已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
