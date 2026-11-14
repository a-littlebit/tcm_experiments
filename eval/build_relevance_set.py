"""生成古籍方人工标注集（索引实现 vs 现有 BM25 实现的前后对照）。

    uv run python eval/build_relevance_set.py

输出 eval/ancient_relevance.jsonl，每行一条待标注候选：
    syndrome_id / name / formula / function / composition / reasons / source_kind /
    label(贴切|勉强|无关, 初始为空) / note

同一批证型各取 top-5，两套实现分别记录，便于同口径对比无关率。
标注规范见 docs/superpowers/specs/2026-11-14-ancient-retrieval-index-design.md §7。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "eval" / "ancient_relevance.jsonl"
INDEX = ROOT / ".cache" / "ancient_index.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"

TOP5 = 5


def index_candidates(sid: str) -> list[dict]:
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    entry = idx["syndromes"].get(sid) or {}
    out = []
    for it in (entry.get("candidates") or [])[:TOP5]:
        out.append({
            "formula": it["name"],
            "function": it.get("function", ""),
            "composition": it.get("composition", []),
            "reasons": it.get("reasons", []),
            "source": it.get("source", ""),
        })
    return out


def bm25_candidates(sid: str, kb, corpus) -> list[dict]:
    """现有实现：从评测用例里取该证型的一条典型输入，走原 BM25 路径。"""
    from agent.diagnose import diagnose
    from agent.normalize import normalize
    from agent.rerank import build_query, _rank_ancient_bm25

    cases = [json.loads(l) for l in
             (ROOT / "eval" / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    case = next((c for c in cases if (c.get("expected") or {}).get("syndrome") == sid), None)
    if not case:
        return []
    hits = normalize(text=case.get("text", ""), clicked=case.get("clicked") or [],
                     modality=case.get("modality") or None, kb=kb)
    top = next((x for x in diagnose(hits, kb) if x.syndrome_id == sid), None)
    if not top:
        return []
    q = build_query(top, hits, kb)
    res = _rank_ancient_bm25(q, top, kb, corpus, exclude=set(), top_k=TOP5, pool=60)
    by_name = {d["name"]: d for d in corpus.docs}
    out = []
    for c in res:
        d = by_name.get(c.name, {})
        out.append({
            "formula": c.name,
            "function": d.get("function", ""),
            "composition": c.composition,
            "reasons": c.rank_reason,
            "source": c.local_source,
        })
    return out


def main() -> None:
    from agent.retrieve import Corpus
    from agent.store import load_knowledge

    kb = load_knowledge()
    corpus = Corpus()
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    rows = []
    for sid, entry in idx["syndromes"].items():
        for impl, items in (("index", index_candidates(sid)),
                            ("bm25", bm25_candidates(sid, kb, corpus))):
            for rank, it in enumerate(items, 1):
                rows.append({
                    "syndrome_id": sid,
                    "syndrome_name": entry["name"],
                    "impl": impl,
                    "rank": rank,
                    **it,
                    "label": "",
                    "note": "",
                })
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                   encoding="utf-8")
    print(f"已写入 {OUT.relative_to(ROOT)}，{len(rows)} 条 "
          f"（index {sum(1 for r in rows if r['impl']=='index')} / "
          f"bm25 {sum(1 for r in rows if r['impl']=='bm25')}）")
    for sid in list(idx["syndromes"])[:3]:
        print(f"\n{sid} {idx['syndromes'][sid]['name']}")
        for r in [x for x in rows if x["syndrome_id"] == sid and x["impl"] == "index"]:
            print(f"  {r['rank']}. {r['formula']:<16} {r['function'][:34]}")


if __name__ == "__main__":
    main()
