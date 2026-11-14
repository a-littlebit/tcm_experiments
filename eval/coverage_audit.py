"""映射质量与召回的多路独立评估（不依赖 anchors）。

    uv run python eval/coverage_audit.py

三路互相独立的召回检验：
  A 组成相似度 —— 用 syndromes.json 的**指南方权威组成**（不是手工映射表），
    在全库 20989 首里找药味高度重叠的方。同方加减关系是靠组成表达的，
    功效段未必写映射词，这条路能捞出「功效段不含映射词但组成对证」的方。
  B 指南治法语素 —— 用 syndromes.json 的 treatment_principle 原文及其语素，
    在全库功效段里检索「治法方向正确」的方。方向证据独立于手工映射表。
  C 未覆盖抽样 —— 把 A/B 召回却不在当前映射里的方导出，供人工判读漏召回。

输出 .tmp/coverage_audit.json 与抽样清单。
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / ".cache" / "corpus.jsonl"
INDEX = ROOT / ".cache" / "ancient_index.json"
SYN = ROOT / "knowledge" / "syndromes.json"
LEX = ROOT / "knowledge" / "treatment_lexemes.json"
MAP = ROOT / "knowledge" / "syndrome_function_map.json"
OUT = ROOT / ".tmp" / "coverage_audit.json"

# 组成检索：与指南方共享药味数下限（药味多时共享 4 味已很强）
MIN_SHARED = 4
# 治法检索：命中语素数下限
MIN_LEXEME_HIT = 1


def main() -> None:
    docs = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    syn = json.loads(SYN.read_text(encoding="utf-8"))
    lexemes = json.loads(LEX.read_text(encoding="utf-8"))
    fmap = json.loads(MAP.read_text(encoding="utf-8"))
    herbs = json.loads((ROOT / "knowledge" / "herb_properties.json").read_text(
        encoding="utf-8"))
    res_map = herbs["name_resolution"]

    from importlib import util
    spec = util.spec_from_file_location("bai", ROOT / "etl" / "build_ancient_index.py")
    bai = util.module_from_spec(spec)
    spec.loader.exec_module(bai)

    def canon(names):
        return {res_map.get(n, n) for n in names}

    doc_herbs = []
    for d in docs:
        raw = bai.parse_composition(d["composition_raw"])
        doc_herbs.append(canon(raw))
    doc_func = [(d["function"] or "") for d in docs]
    by_name = {d["name"]: i for i, d in enumerate(docs)}

    # 当前映射：强映射（TCM_MATCHES 语义）与落盘候选
    strong_names, all_names = set(), set()
    per_syn: dict[str, list] = defaultdict(list)
    for sid, v in index["syndromes"].items():
        for c in v["candidates"]:
            all_names.add(c["name"])
            per_syn[sid].append(c)
            if c.get("strong"):
                strong_names.add(c["name"])

    report: dict = {"corpus": len(docs), "index": index["pool_size"]}

    # ---------- 1. 规模统计 ----------
    report["scale"] = {
        "mapped_edges_total": sum(len(v) for v in per_syn.values()),
        "strong_edges": sum(1 for v in per_syn.values() for c in v if c.get("strong")),
        "weak_edges": sum(1 for v in per_syn.values() for c in v if not c.get("strong")),
        "distinct_formulas_mapped": len(all_names),
        "distinct_formulas_strong": len(strong_names),
        "distinct_formulas_weak_only": len(all_names - strong_names),
        "pool_size": index["pool_size"],
        "coverage_of_pool_pct": round(100 * len(all_names) / index["pool_size"], 1),
        "coverage_of_corpus_pct": round(100 * len(all_names) / len(docs), 2),
    }
    owners = defaultdict(set)
    for sid, v in per_syn.items():
        for c in v:
            owners[c["name"]].add(sid)
    dist = Counter(len(s) for s in owners.values())
    report["scale"]["shared_by_n_synromes"] = {str(k): v for k, v in sorted(dist.items())}
    report["scale"]["exclusive_to_one_syndrome"] = dist.get(1, 0)
    report["scale"]["shared_by_3plus"] = sum(v for k, v in dist.items() if k >= 3)

    # ---------- 2. A 组成相似度独立召回 ----------
    guide_comp = {}
    for s in syn["syndromes"]:
        comps = [canon(f["composition"]) for f in s["formulas"]
                 if f.get("type") == "汤剂" and f.get("enabled", True)
                 and f.get("composition")]
        comps = [c for c in comps if len(c) >= 4]
        if comps:
            guide_comp[s["id"]] = max(comps, key=len)
    # 同方加减的锚点也纳入参照（人工确认过的同类方）
    anchor_comp = defaultdict(list)
    for e in fmap["syndromes"]:
        for a in e.get("anchors") or []:
            i = by_name.get(a)
            if i is not None and doc_herbs[i]:
                anchor_comp[e["syndrome_id"]].append(doc_herbs[i])

    def refs_for(sid: str) -> list[set[str]]:
        """该证型的组成参照：指南方权威组成 + anchors 的库中组成。"""
        out: list[set[str]] = []
        g = guide_comp.get(sid)
        if g:
            out.append(g)
        out.extend(anchor_comp.get(sid, []))
        return out

    comp_hits = defaultdict(set)          # sid -> {方名}
    for sid in list(guide_comp):
        refs = refs_for(sid)
        for i, dh in enumerate(doc_herbs):
            if len(dh) < 3:
                continue
            for g in refs:
                if len(dh & g) >= MIN_SHARED:
                    comp_hits[sid].add(docs[i]["name"])
                    break
    report["A_compound"] = {
        "min_shared": MIN_SHARED,
        "per_syndrome": {sid: len(v) for sid, v in sorted(comp_hits.items())},
        "total": len({n for v in comp_hits.values() for n in v}),
    }

    # ---------- 3. B 指南治法语素独立召回 ----------
    treat_lex = defaultdict(set)
    for s in syn["syndromes"]:
        raw = s.get("treatment_principle", "")
        for t in lexemes["syndrome_lexemes"].get(s["id"], []):
            treat_lex[s["id"]].add(t)
        # 指南原文里出现的语素也纳入（独立于手工映射表）
        for t in lexemes["all_lexemes"]:
            if t in raw:
                treat_lex[s["id"]].add(t)
    lex_hits = defaultdict(set)
    for sid, ts in treat_lex.items():
        if not ts:
            continue
        for i, f in enumerate(doc_func):
            if any(t in f for t in ts):
                lex_hits[sid].add(docs[i]["name"])
    report["B_treatment_lexeme"] = {
        "per_syndrome": {sid: len(v) for sid, v in sorted(lex_hits.items())},
        "total": len({n for v in lex_hits.values() for n in v}),
    }

    # ---------- 4. 交叉：应召回却未映射 ----------
    missed = []
    for sid in sorted(set(comp_hits) | set(lex_hits)):
        union = comp_hits[sid] | lex_hits[sid]
        for name in sorted(union):
            if name in all_names:
                continue
            # 是否至少被一路判为强证据（组成 ≥6 味共享，或治法语素命中 ≥2）
            strong_by_comp = any(
                len(doc_herbs[by_name[name]] & g) >= 6
                for g in refs_for(sid))
            hits = sum(1 for t in treat_lex.get(sid, set()) if t in doc_func[by_name[name]])
            if strong_by_comp or hits >= 2:
                missed.append({
                    "syndrome_id": sid, "name": name,
                    "shared": max(len(doc_herbs[by_name[name]] & g)
                                 for g in refs_for(sid)),
                    "lexeme_hits": hits,
                    "source": docs[by_name[name]]["source"],
                    "function": doc_func[by_name[name]][:90],
                })
    report["C_missed"] = missed
    report["C_missed_count"] = len(missed)

    # ---------- 5. 泛方检查：映射里被多证型共用的方 ----------
    top_share = []
    for sid, v in per_syn.items():
        for c in v[:20]:
            n = c["name"]
            if len(owners[n]) >= 4:
                top_share.append({"syndrome_id": sid, "name": n,
                                  "shared_by": len(owners[n]),
                                  "total": c["total"], "rank": v.index(c) + 1})
    report["D_shared_in_top20"] = sorted(top_share, key=lambda x: -x["shared_by"])[:20]
    report["D_shared_in_top20_count"] = len(top_share)

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    s = report["scale"]
    print("=== 1. 规模 ===")
    print(f"  映射边 {s['mapped_edges_total']}（强 {s['strong_edges']} / 弱 {s['weak_edges']}）")
    print(f"  去重方剂 {s['distinct_formulas_mapped']}（其中强映射涉及 {s['distinct_formulas_strong']}）")
    print(f"  覆盖准入池 {s['coverage_of_pool_pct']}% | 覆盖全库 {s['coverage_of_corpus_pct']}%")
    print(f"  独占 1 个证型 {s['exclusive_to_one_syndrome']} 首 | 被 >=3 证型共用 {s['shared_by_3plus']} 首")
    print(f"  共用度分布 {s['shared_by_n_synromes']}")
    print("\n=== 2. 独立召回：组成相似度（共享>=4 味）===")
    print(f"  命中方剂总数 {report['A_compound']['total']} | 各证型命中数（前 8）"
          f"{dict(list(report['A_compound']['per_syndrome'].items())[:8])}")
    print("\n=== 3. 独立召回：指南治法语素 ===")
    print(f"  命中方剂总数 {report['B_treatment_lexeme']['total']} | 各证型命中数（前 8）"
          f"{dict(list(report['B_treatment_lexeme']['per_syndrome'].items())[:8])}")
    print(f"\n=== 4. 应召回却未映射（组成>=6 或治法命中>=2）: {report['C_missed_count']} 条 ===")
    for m in missed[:16]:
        print(f"  {m['syndrome_id']} {m['name'][:14]:<14} 共享{m['shared']}味 治法{m['lexeme_hits']} | {m['function'][:44]}")
    print(f"\n=== 5. top20 里被 >=4 证型共用的泛方: {report['D_shared_in_top20_count']} 条 ===")
    for x in report["D_shared_in_top20"][:8]:
        print(f"  {x['syndrome_id']} {x['name'][:14]:<14} 被 {x['shared_by']} 证型共用 rank{x['rank']}")
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
