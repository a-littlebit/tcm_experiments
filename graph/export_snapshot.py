"""L1：把源 JSON 反规范化成确定性图快照（纯标准库，无需 GPU / 模型 / driver）。

    uv run python -c "from graph.export_snapshot import export; export('graph/snapshot')"

产物 graph/snapshot/ 随仓库提交，重放导入时不需要源数据、不需要 GPU 与模型缓存。
设计见 docs/superpowers/specs/2026-11-14-neo4j-migration-design.md §8。

确定性纪律：集合先排序、按主键排序、浮点原样搬运不重算、Meta 用 sort_keys 序列化。
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1

# 读取输入：快照要从中派生节点表与边表
SOURCES = {
    "knowledge/syndromes.json": ROOT / "knowledge" / "syndromes.json",
    "knowledge/l1_symptoms.json": ROOT / "knowledge" / "l1_symptoms.json",
    "knowledge/herb_properties.json": ROOT / "knowledge" / "herb_properties.json",
    "knowledge/safety_rules.json": ROOT / "knowledge" / "safety_rules.json",
    "knowledge/syndrome_function_map.json": ROOT / "knowledge" / "syndrome_function_map.json",
    ".cache/corpus.jsonl": ROOT / ".cache" / "corpus.jsonl",
    ".cache/ancient_index.json": ROOT / ".cache" / "ancient_index.json",
}
# 参与 source_hashes 的**源数据**。不含 .cache/ancient_index.json——它是本流程的
# 派生索引而非源，每次重建索引都会变，若计入哈希会让快照立刻"过期"而无法导入。
# 图谱与静态索引的一致性由 tests/test_graph_retrieve.py 的等价测试兜住。
HASHED_SOURCES = {k: v for k, v in SOURCES.items() if k != ".cache/ancient_index.json"}

# 与 etl/build_ancient_index.py::parse_composition 完全一致的切分规则。
DOSAGE_TAIL = re.compile(
    r"[\s\d\.．,，]*[0-9０-９一二三四五六七八九十百半]+[\s\.．]*"
    r"(g|G|克|千克|两|钱|分|厘|斤|升|合|枚|片|个|只|具|条|寸|ml|毫升|撮|握|斗|升许)+.*$"
)
PAREN = re.compile(r"[（(][^）)]*[）)]")
SPLIT = re.compile(r"[、，,；;。\s]+")


def parse_composition(raw: str) -> list[str]:
    text = PAREN.sub("", raw or "")
    out: list[str] = []
    for chunk in SPLIT.split(text):
        name = DOSAGE_TAIL.sub("", chunk).strip(" 　.。")
        if not name or not (2 <= len(name) <= 8) or name in out:
            continue
        out.append(name)
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sid(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def formula_id(name: str, source: str, raw: str) -> str:
    return sid(f"{name}|{source}|{raw}")


def _json(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _json_preserve(row: dict) -> str:
    """Meta 专用：保持原始 JSON 的键顺序。

    compose.py 会按 documents 的插入顺序生成「判据来源」与 citations；
    若这里 sort_keys，图谱路线的医生端文本顺序会变（内容相同但逐字段 diff 失败）。
    源文件内容固定，插入顺序确定，因此不排序仍满足字节确定性。
    """
    return json.dumps(row, ensure_ascii=False)


def _write(path: Path, rows: list[dict], key) -> int:
    """按主键排序后逐行写 JSON，保证字节确定。"""
    rows = sorted(rows, key=key)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(_json(r) + "\n")
    return len(rows)


def _load(rel: str):
    p = SOURCES[rel]
    if rel.endswith(".jsonl"):
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return json.loads(p.read_text(encoding="utf-8"))


def export(out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    syn = _load("knowledge/syndromes.json")
    l1 = _load("knowledge/l1_symptoms.json")
    herbs_doc = _load("knowledge/herb_properties.json")
    safety = _load("knowledge/safety_rules.json")
    fmap = _load("knowledge/syndrome_function_map.json")
    corpus = _load(".cache/corpus.jsonl")
    index = _load(".cache/ancient_index.json")

    map_by_id = {e["syndrome_id"]: e for e in fmap["syndromes"]}
    resolution: dict[str, str] = herbs_doc["name_resolution"]
    herbs: list[dict] = herbs_doc["herbs"]
    herb_names = {h["name"] for h in herbs}

    # ---- 方剂与出处 ----
    formula_by_name: dict[str, str] = {}
    formula_rows: list[dict] = []
    source_rows: dict[str, dict] = {}
    contains_rows: list[dict] = []
    sourced_rows: list[dict] = []
    unresolved = 0

    for d in corpus:
        name = d["name"]
        source = d["source"] or ""
        raw = d["composition_raw"] or ""
        fid = formula_id(name, source, raw)
        formula_by_name[name] = fid
        comp = parse_composition(raw)
        formula_rows.append({
            "formula_id": fid, "name": name,
            "function": d.get("function") or "", "composition_raw": raw,
            "composition": comp, "usage": d.get("usage") or "",
            "authority": d.get("authority"), "variants": d.get("variants"),
            "source": source,
        })
        srcid = sid(source.strip())
        source_rows.setdefault(srcid, {"source_id": srcid, "name": source,
                                       "kind": _source_kind(source)})
        sourced_rows.append({"formula_id": fid, "source_id": srcid})
        for h in comp:
            # 方剂书写名（炙甘草/姜半夏）先归一到 Herb 规范名，否则导入时
            # MATCH (h:TCM_Herb {name:...}) 匹配不到，14.5 万条边会大面积丢失。
            canon = resolution.get(h, h)
            if canon not in herb_names:
                # 未收录写法多数是 composition_raw 里混入的说明文字被切分出来的
                # 噪声（如「①熏洗方：五味」「《千金翼》有杏仁」），不建占位节点，
                # 避免把 1.3 万个垃圾词灌进图谱；丢弃数量记入 manifest 以便核查。
                unresolved += 1
                continue
            contains_rows.append({"formula_id": fid, "herb_name": canon, "raw_name": h})

    # ---- 药材：自带别名 ∪ name_resolution 映射键 ----
    aliases_by_herb: dict[str, set[str]] = {h["name"]: set(h.get("aliases") or [])
                                            for h in herbs}
    for alias, canon in resolution.items():
        if canon in aliases_by_herb:
            aliases_by_herb[canon].add(alias)
    herb_rows = []
    for h in herbs:
        row = {k: v for k, v in h.items() if k != "aliases"}
        row["aliases"] = sorted(aliases_by_herb[h["name"]])
        herb_rows.append(row)

    # ---- 证型 / 原子 / 指南方 ----
    syndrome_rows = []
    for s in syn["syndromes"]:
        m = map_by_id[s["id"]]
        syndrome_rows.append({
            "syndrome_id": s["id"], "name": s["name"],
            "treatment_principle": s["treatment_principle"],
            "primary": s["primary"], "secondary": s["secondary"],
            "tongue": s["tongue"], "pulse": s["pulse"],
            "treatment": m["treatment"], "manifestations": m["manifestations"],
            "anchors": m["anchors"], "exclude": m.get("exclude", []),
        })

    atom_rows = []
    for a in l1["symptoms"]:
        row = {k: v for k, v in a.items() if k != "id"}
        row["atom_id"] = a["id"]
        atom_rows.append(row)

    known_atoms = {a["id"] for a in l1["symptoms"]}
    criterion_rows = []
    guide_rows = []
    recommend_rows = []
    for s in syn["syndromes"]:
        for tier in ("primary", "secondary"):
            for crit in s[tier]:
                atoms = [alt["atom"] for alt in (crit.get("alternatives") or [])
                         if "atom" in alt and alt["atom"] in known_atoms]
                atoms += [m["atom"] for m in (crit.get("modifiers") or [])
                          if "atom" in m and m["atom"] in known_atoms]
                for aid in dict.fromkeys(atoms):
                    criterion_rows.append({
                        "syndrome_id": s["id"], "atom_id": aid,
                        "no": crit["no"], "tier": tier,
                        "alternatives": crit.get("alternatives") or [],
                        "modifiers": crit.get("modifiers") or [],
                        "src": crit.get("src", ""),
                    })
        for f in s["formulas"]:
            if f.get("type") != "汤剂":
                continue
            comp_raw = f.get("composition")
            if isinstance(comp_raw, str):
                try:
                    comp = list(ast.literal_eval(comp_raw))
                except (ValueError, SyntaxError):
                    comp = parse_composition(comp_raw)
            else:
                comp = list(comp_raw or [])
            gfid = sid(f"{s['id']}|{f['name']}")
            guide_rows.append({
                "gf_id": gfid, "syndrome_id": s["id"], "name": f["name"],
                "evidence": f.get("evidence", ""), "strength": f.get("strength", ""),
                "enabled": str(f.get("enabled", "True")),
                "composition": comp, "dosage": f.get("dosage", ""),
                "course": f.get("course", ""),
            })
            recommend_rows.append({"syndrome_id": s["id"], "gf_id": gfid})

    # ---- 证型 -> 古籍候选（MATCHES，分数原样搬运）----
    matches_rows = []      # 强映射（evidence >= STRONG_MIN）→ TCM_MATCHES
    cand_rows = []        # 候选池成员 → TCM_CANDIDATE_FOR
    missing: list[str] = []
    for sid_, entry in index["syndromes"].items():
        for rank, c in enumerate(entry["candidates"], 1):
            fid = formula_by_name.get(c["name"])
            if fid is None:
                missing.append(c["name"])
                continue
            sc = c["scores"]
            row = {
                "syndrome_id": sid_, "formula_id": fid, "rank": rank,
                "sem": sc["sem"], "lex": sc["lex"], "comp": sc["comp"],
                "auth": sc["auth"], "total": c["total"],
                "reasons": c["reasons"], "name": c["name"],
                "function": c.get("function", ""), "composition": c.get("composition", []),
                "source": c.get("source", ""), "usage": c.get("usage", ""),
                "authority": c.get("authority"),
                "strong": bool(c.get("strong")),
                # evidence = 词面 + 组成的证据分，落到边上后查询侧可按阈值动态分级，
                # 不必只靠 strong 布尔这一刀。
                "evidence": (c.get("scores") or {}).get("evidence"),
            }
            (matches_rows if row["strong"] else cand_rows).append(row)

    if missing:
        raise RuntimeError(f"索引候选中 {len(missing)} 首不在语料，例：{missing[:3]}")

    # ---- 禁忌关系 ----
    incompat_rows = []
    antagon_rows = []
    for key, bucket in (("incompatibility_18", incompat_rows),
                        ("antagonism_19", antagon_rows)):
        for pair in safety[key]["pairs"]:
            for a in pair.get("a") or []:
                for b in pair.get("b") or []:
                    bucket.append({"herb_a": a, "herb_b": b, "rule_id": pair.get("id", "")})

    # ---- Meta：原始完整 JSON，保证父类算法逐字复用 ----
    herbs_meta = {k: v for k, v in herbs_doc.items() if k != "name_resolution"}
    meta_rows = [
        {"key": "l1", "payload": _json_preserve(l1)},
        {"key": "syndromes", "payload": _json_preserve(syn)},
        {"key": "safety", "payload": _json_preserve(safety)},
        {"key": "herbs", "payload": _json_preserve(herbs_meta)},
        {"key": "function_map", "payload": _json_preserve(fmap)},
    ]

    counts = {
        "syndrome": _write(out / "nodes_syndrome.jsonl", syndrome_rows, lambda r: r["syndrome_id"]),
        "atom": _write(out / "nodes_atom.jsonl", atom_rows, lambda r: r["atom_id"]),
        "herb": _write(out / "nodes_herb.jsonl", herb_rows, lambda r: r["name"]),
        "formula": _write(out / "nodes_formula.jsonl", formula_rows, lambda r: r["formula_id"]),
        "source": _write(out / "nodes_source.jsonl", list(source_rows.values()),
                         lambda r: r["source_id"]),
        "guide_formula": _write(out / "nodes_guide_formula.jsonl", guide_rows,
                                lambda r: r["gf_id"]),
        "meta": _write(out / "nodes_meta.jsonl", meta_rows, lambda r: r["key"]),
        "contains": _write(out / "edges_contains.jsonl", contains_rows,
                           lambda r: (r["formula_id"], r["herb_name"])),
        "sourced_from": _write(out / "edges_sourced_from.jsonl", sourced_rows,
                               lambda r: r["formula_id"]),
        "matches": _write(out / "edges_matches.jsonl", matches_rows,
                          lambda r: (r["syndrome_id"], r["rank"])),
        "candidates": _write(out / "edges_candidates.jsonl", cand_rows,
                             lambda r: (r["syndrome_id"], r["rank"])),
        "criterion": _write(out / "edges_criterion.jsonl", criterion_rows,
                            lambda r: (r["syndrome_id"], r["tier"], r["no"], r["atom_id"])),
        "recommends": _write(out / "edges_recommends.jsonl", recommend_rows,
                             lambda r: (r["syndrome_id"], r["gf_id"])),
        "incompatible": _write(out / "edges_incompatible.jsonl", incompat_rows,
                               lambda r: (r["rule_id"], r["herb_a"], r["herb_b"])),
        "antagonizes": _write(out / "edges_antagonizes.jsonl", antagon_rows,
                              lambda r: (r["rule_id"], r["herb_a"], r["herb_b"])),
        "alias_count": len(resolution),
        "contains_unresolved": unresolved,
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": "graph/export_snapshot.py",
        "source_hashes": {rel: digest(p) for rel, p in sorted(HASHED_SOURCES.items())},
        "counts": counts,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    return manifest


def _source_kind(source: str) -> str:
    if "药典" in source:
        return "药典"
    if source.startswith("《"):
        return "典籍/方书"
    if "方" in source:
        return "个人经验方"
    return "其他"


if __name__ == "__main__":
    m = export(ROOT / "graph" / "snapshot")
    print(f"已写入 {ROOT / 'graph' / 'snapshot'}：{m['counts']}")
