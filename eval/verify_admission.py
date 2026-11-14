"""验证准入粗筛是否漏掉高质量方：对全库 20989 首跑与构建脚本相同的三路打分。

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      D:/workspace/env/miniconda3/envs/py310/python.exe eval/verify_admission.py

只读验证：不修改索引、知识库或任何入库数据文件。
中间结果写 .tmp/admission_check.json；复核用的快照见 eval/admission_check.json。
审计结论见 eval/ADMISSION_AUDIT.md。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "etl" / "build_ancient_index.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "etl" / "build_ancient_index.py"), "__name__": "bai"}
exec(compile(src.split("def main(")[0], "bai", "exec"), ns)

sys.path.insert(0, str(ROOT / "eval"))
from legacy_admission import (build_legacy_pool, legacy_parse_composition,
                              LEGACY_ADMISSION_TERMS, LEGACY_FOOD_FORM,
                              LEGACY_MODERN_FORM, LEGACY_MODERN_NAME,
                              LEGACY_MODERN_FUNC, LEGACY_MODERN_USAGE,
                              LEGACY_CLASSIC_LEAD, LEGACY_OTHER_DEPT)

build_pool = ns.get("build_clean_pool")   # 新口径（2026-11-14 起）
parse_composition = ns["parse_composition"]
query_terms = ns["query_terms"]
bm25_scores = ns["bm25_scores"]

import numpy as np
from sentence_transformers import SentenceTransformer

docs = [json.loads(l) for l in (ROOT / ".cache" / "corpus.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]
syn_doc = json.loads((ROOT / "knowledge" / "syndromes.json").read_text(encoding="utf-8"))
l1_doc = json.loads((ROOT / "knowledge" / "l1_symptoms.json").read_text(encoding="utf-8"))
herb_doc = json.loads((ROOT / "knowledge" / "herb_properties.json").read_text(encoding="utf-8"))
map_doc = json.loads((ROOT / "knowledge" / "syndrome_function_map.json").read_text(encoding="utf-8"))
index = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))

canon_map = herb_doc["name_resolution"]
all_anchors = {a for e in map_doc["syndromes"] for a in (e.get("anchors") or [])}
legacy_pool = set(build_legacy_pool(docs, all_anchors))
pool = set(build_pool(docs, all_anchors)) if build_pool else legacy_pool
print(f"历史口径准入池 {len(legacy_pool)} 首；当前口径 {len(pool)} 首")
indexed = {c["name"] for v in index["syndromes"].values() for c in v["candidates"]}
by_name = {d["name"]: d for d in docs}


def canon(names):
    return {canon_map.get(n, n) for n in names}


comps = [canon(parse_composition(d["composition_raw"])) for d in docs]
texts = [f"{d['name']} {d['function']} {d['composition_raw']}" for d in docs]
func_texts = [d["function"] or "" for d in docs]

guide = {}
for e in map_doc["syndromes"]:
    sid = e["syndrome_id"]
    base = [canon(f["composition"]) for f in
            next(s for s in syn_doc["syndromes"] if s["id"] == sid)["formulas"]
            if f.get("type") == "汤剂" and f.get("enabled", True) and f.get("composition")]
    for name in e.get("anchors") or []:
        d = by_name.get(name)
        if not d:
            continue
        c = canon(parse_composition(d["composition_raw"]))
        if not c:
            continue
        if max((len(c & g) / len(c | g) for g in base), default=0.0) >= 0.30:
            base.append(c)
    guide[sid] = base

queries = {}
for e in map_doc["syndromes"]:
    label = "，".join(e["treatment"] + e["manifestations"])
    queries[e["syndrome_id"]] = (
        f"{e['name']}。治法：{'、'.join(e['treatment'])}。主治：{label}。")

print(f"全库 {len(docs)} 首，准入池 {len(pool)} 首，落盘索引 {len(indexed)} 首")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cuda")
q_ids = list(queries)
q_emb = model.encode([queries[k] for k in q_ids], normalize_embeddings=True,
                     batch_size=16, show_progress_bar=False)
d_emb = model.encode(func_texts, normalize_embeddings=True,
                     batch_size=256, show_progress_bar=False)
sim = q_emb @ d_emb.T
print("语义矩阵", sim.shape)

W_SEM, W_LEX, W_COMP, W_AUTH = 0.35, 0.25, 0.25, 0.15
SEM_LO, SEM_HI = 0.60, 0.82
result = {"pool_size": len(pool), "corpus_size": len(docs),
          "indexed_size": len(indexed), "syndromes": {}}

for qi, sid in enumerate(q_ids):
    entry = next(e for e in map_doc["syndromes"] if e["syndrome_id"] == sid)
    terms, treat = query_terms(entry, l1_doc["symptoms"])
    lex, _ = bm25_scores(terms + treat * 3, texts)
    lex_max = max(lex) or 1.0
    gcomps = guide[sid]
    scored = []
    for j in range(len(docs)):
        c = comps[j]
        jac = max((len(c & g) / len(c | g) for g in gcomps), default=0.0) if c else 0.0
        s_sem = min(1.0, max(0.0, (float(sim[qi][j]) - SEM_LO) / (SEM_HI - SEM_LO)))
        s_lex = lex[j] / lex_max
        auth = float(docs[j].get("authority") or 0.6)
        total = W_SEM * s_sem + W_LEX * s_lex + W_COMP * jac + W_AUTH * auth
        evidence = W_LEX * s_lex + W_COMP * jac     # 只算词面+组成，剔除背景分
        scored.append((total, evidence, j, {"sem": round(s_sem, 3),
                                            "lex": round(s_lex, 3),
                                            "comp": round(jac, 3),
                                            "auth": round(auth, 3)}))
    scored.sort(key=lambda x: -x[0])
    by_ev = sorted(scored, key=lambda x: -x[1])

    def pack(rows):
        out = []
        for total, ev, j, parts in rows:
            d = docs[j]
            out.append({"name": d["name"], "total": round(total, 3),
                        "evidence": round(ev, 3), "in_pool": j in pool,
                        "in_index": d["name"] in indexed,
                        "scores": parts, "source": d["source"],
                        "function": (d["function"] or "")[:110]})
        return out

    result["syndromes"][sid] = {
        "name": entry["name"],
        "top20_by_total": pack(scored[:20]),
        "top20_by_evidence": pack(by_ev[:20]),
    }

out = ROOT / ".tmp" / "admission_check.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

# 汇总
tot_out = ev_out = 0
tot_out_ev = ev_out_ev = 0
for sid, v in result["syndromes"].items():
    tot_out += sum(1 for c in v["top20_by_total"] if not c["in_pool"])
    ev_out += sum(1 for c in v["top20_by_evidence"] if not c["in_pool"])
    tot_out_ev += sum(1 for c in v["top20_by_total"][:5] if not c["in_pool"])
    ev_out_ev += sum(1 for c in v["top20_by_evidence"][:5] if not c["in_pool"])
print(f"\n每证型全库 top20（23×20=460 位）中落在准入池外的:")
print(f"  按 total 排序: {tot_out} 位 (前5名内 {tot_out_ev} 位)")
print(f"  按证据分排序: {ev_out} 位 (前5名内 {ev_out_ev} 位)")
print(f"\n已写入 {out}")
