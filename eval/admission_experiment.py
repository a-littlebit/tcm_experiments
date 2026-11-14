"""准入配置对比实验：相关度判定能否完全交给融合检索？

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      D:/workspace/env/miniconda3/envs/py310/python.exe eval/admission_experiment.py

配置：
  A 现状       ①词表 +②名 +③说明书 +④科属 +⑤药味>=3      池 1830
  B 取消①      保留②③④⑤                                  池 ?
  C 取消①④    保留②③⑤                                   池 ?
  D 取消全部    只留全库                                    池 20989

金标准正例：映射表 anchors（人工权威核对过的同类方）。
噪声代理：OTHER_DEPT 关键词命中的他科方占比。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "etl" / "build_ancient_index.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "etl" / "build_ancient_index.py"), "__name__": "bai"}
exec(compile(src.split("def main(")[0], "bai", "exec"), ns)

sys.path.insert(0, str(ROOT / "eval"))
from legacy_admission import (legacy_parse_composition,
                              LEGACY_ADMISSION_TERMS, LEGACY_FOOD_FORM,
                              LEGACY_MODERN_FORM, LEGACY_MODERN_NAME,
                              LEGACY_MODERN_FUNC, LEGACY_MODERN_USAGE,
                              LEGACY_CLASSIC_LEAD, LEGACY_OTHER_DEPT)

# 四配置对照一律使用**历史口径**常量（2026-11-14 改造前），使本脚本始终
# 能复现当初的对比结论；当前口径的评估改用 eval/recall_eval.py。
ADM, MF, FF, MN = (LEGACY_ADMISSION_TERMS, LEGACY_MODERN_FORM,
                    LEGACY_FOOD_FORM, LEGACY_MODERN_NAME)
MFU, MU, CL, OD = (LEGACY_MODERN_FUNC, LEGACY_MODERN_USAGE,
                    LEGACY_CLASSIC_LEAD, LEGACY_OTHER_DEPT)
parse = legacy_parse_composition   # 历史口径的切分规则

docs = [json.loads(l) for l in (ROOT / ".cache" / "corpus.jsonl").read_text(
    encoding="utf-8").splitlines() if l.strip()]
syn_doc = json.loads((ROOT / "knowledge" / "syndromes.json").read_text(encoding="utf-8"))
l1_doc = json.loads((ROOT / "knowledge" / "l1_symptoms.json").read_text(encoding="utf-8"))
herb_doc = json.loads((ROOT / "knowledge" / "herb_properties.json").read_text(encoding="utf-8"))
map_doc = json.loads((ROOT / "knowledge" / "syndrome_function_map.json").read_text(encoding="utf-8"))
canon_map = herb_doc["name_resolution"]
by_name = {d["name"]: d for d in docs}

anchor_map = {}
for e in map_doc["syndromes"]:
    for a in e.get("anchors") or []:
        if a in by_name:
            anchor_map.setdefault(a, set()).add(e["syndrome_id"])


def keep(d, word=True, name=True, manual=True, dept=True, herbs=True):
    f = d["function"] or ""
    if word and not (d["name"] in anchor_map or any(t in f for t in ADM)):
        return False
    if name and (MF.search(d["name"]) or FF.search(d["name"]) or MN.search(d["name"])):
        return False
    if manual and (MFU.search(f) and MU.search(d["usage"] or "") and not CL.search(f)):
        return False
    if dept and not (d["name"] in anchor_map or not OD.search(f)):
        return False
    if herbs and len(parse(d["composition_raw"])) < 3:
        return False
    return True


CONFIGS = {
    "A 现状": dict(word=True, name=True, manual=True, dept=True, herbs=True),
    "B 取消①词表": dict(word=False, name=True, manual=True, dept=True, herbs=True),
    "C 取消①④": dict(word=False, name=True, manual=True, dept=False, herbs=True),
    "D 全取消": dict(word=False, name=False, manual=False, dept=False, herbs=False),
}

pools = {k: [i for i, d in enumerate(docs) if keep(d, **kw)] for k, kw in CONFIGS.items()}
for k, p in pools.items():
    print(f"  {k:12s} 池 {len(p):6d} 首")

import numpy as np
from sentence_transformers import SentenceTransformer

comps = [{canon_map.get(n, n) for n in parse(d["composition_raw"])} for d in docs]
texts = [f"{d['name']} {d['function']} {d['composition_raw']}" for d in docs]
func_texts = [d["function"] or "" for d in docs]

guide = {}
for e in map_doc["syndromes"]:
    sid = e["syndrome_id"]
    base = [canon_map and {canon_map.get(n, n) for n in f["composition"]}
            for f in next(s for s in syn_doc["syndromes"] if s["id"] == sid)["formulas"]
            if f.get("type") == "汤剂" and f.get("enabled", True) and f.get("composition")]
    for name in e.get("anchors") or []:
        d = by_name.get(name)
        if not d:
            continue
        c = {canon_map.get(n, n) for n in parse(d["composition_raw"])}
        if c and max((len(c & g) / len(c | g) for g in base), default=0.0) >= 0.30:
            base.append(c)
    guide[sid] = base

queries = {}
for e in map_doc["syndromes"]:
    label = "，".join(e["treatment"] + e["manifestations"])
    queries[e["syndrome_id"]] = f"{e['name']}。治法：{'、'.join(e['treatment'])}。主治：{label}。"

model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cuda")
q_ids = list(queries)
q_emb = model.encode([queries[k] for k in q_ids], normalize_embeddings=True,
                     batch_size=16, show_progress_bar=False)
d_emb = model.encode(func_texts, normalize_embeddings=True, batch_size=256,
                     show_progress_bar=False)
sim = q_emb @ d_emb.T
print("  全库语义矩阵", sim.shape, "完成\n")

W_SEM, W_LEX, W_COMP, W_AUTH = 0.35, 0.25, 0.25, 0.15
SEM_LO, SEM_HI = 0.60, 0.82
out = {}

for cfg, pool in pools.items():
    pset = set(pool)
    lex_cache = {}
    rec = {}
    for qi, sid in enumerate(q_ids):
        entry = next(e for e in map_doc["syndromes"] if e["syndrome_id"] == sid)
        terms, treat = ns["query_terms"](entry, l1_doc["symptoms"])
        # 只对池内算 BM25（与构建脚本一致）
        lex, _ = ns["bm25_scores"](terms + treat * 3, [texts[i] for i in pool])
        lex_max = max(lex) or 1.0
        gcomps = guide[sid]
        scored = []
        for k, j in enumerate(pool):
            c = comps[j]
            jac = max((len(c & g) / len(c | g) for g in gcomps), default=0.0) if c else 0.0
            s_sem = min(1.0, max(0.0, (float(sim[qi][j]) - SEM_LO) / (SEM_HI - SEM_LO)))
            s_lex = lex[k] / lex_max
            auth = float(docs[j].get("authority") or 0.6)
            total = W_SEM * s_sem + W_LEX * s_lex + W_COMP * jac + W_AUTH * auth
            scored.append((total, j))
        scored.sort(key=lambda x: -x[0])
        order = [j for _, j in scored]
        pos = {j: r for r, j in enumerate(order, 1)}
        # anchors 召回
        for a, sids in anchor_map.items():
            if sid not in sids:
                continue
            j = next((i for i, d in enumerate(docs) if d["name"] == a), None)
            if j is None:
                continue
            r = pos.get(j)
            rec.setdefault(a, {})[sid] = r
        # 他科方比例
        other5 = sum(1 for _, j in scored[:5] if OD.search(docs[j]["function"] or ""))
        other20 = sum(1 for _, j in scored[:20] if OD.search(docs[j]["function"] or ""))
        rec.setdefault("_noise", {})[sid] = (other5, other20, len(scored))
    # 汇总
    r20 = r50 = r100 = tot = 0
    for a, per in rec.items():
        if a == "_noise":
            continue
        for sid, r in per.items():
            tot += 1
            if r and r <= 20: r20 += 1
            if r and r <= 50: r50 += 1
            if r and r <= 100: r100 += 1
    noise5 = sum(v[0] for v in rec["_noise"].values())
    noise20 = sum(v[1] for v in rec["_noise"].values())
    out[cfg] = dict(pool=len(pool), anchors=len(anchor_map), total=tot,
                    r20=r20, r50=r50, r100=r100,
                    noise5=noise5, noise20=noise20, top5=115, top20=460)
    o = out[cfg]
    print(f"  {cfg:12s} 池 {o['pool']:6d} | anchors 召回(该证型可召回数={tot}) "
          f"top20 {o['r20']:3d} ({100*o['r20']/tot:4.1f}%) "
          f"top50 {o['r50']:3d} top100 {o['r100']:3d} | "
          f"他科方 top5 {noise5:3d}/115 ({100*noise5/115:4.1f}%) "
          f"top20 {noise20:3d}/460 ({100*noise20/460:4.1f}%)")

(ROOT / "eval" / "admission_experiment.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n  已写入 .tmp/admission_experiment.json")
