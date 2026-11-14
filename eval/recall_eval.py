"""索引质量评估：anchors 召回 + 他科方噪声 + 与历史基线对比。

    uv run python eval/recall_eval.py

每次重建索引后都应跑一遍。两个指标：
- anchors 召回：人工权威核对过的同类方进了多少（top5 / top20 / top100）
- 他科方占比：功效段命中他科关键词的方在 top5 / top20 的比例（噪声代理）

历史基线（2026-11-14 改造前，准入池 1830 / 旧准入规则）：
  anchors top20 召回 30/67 (44.8%)；他科方 top5 2.6%、top20 2.4%
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / ".cache" / "ancient_index.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"
MAP = ROOT / "knowledge" / "syndrome_function_map.json"

# 历史基线：改造前的准入与打分结果
BASELINE = {"anchors_top20": 30, "anchors_total": 67,
             "other_top5": 2.6, "other_top20": 2.4}

# 他科关键词（评估用；准入层已用同一口径排除，此处只做比例统计）
OTHER = re.compile if False else None  # 占位，见下方实际定义


def other_dept_regex():
    import re
    return re.compile(
        r"(经行|月经|带下|胎动|妊娠|产后|雀目|眼目|目赤|目昏|疮疡|痈疽|"
        r"痔疮|痔漏|鹅掌风|癣|疹|痘|惊风|搐搦|瘟疫|时行|疟疾|正疟|温疟|瘴疟|"
        r"跌打|骨折|金疮|汤火|烧伤|喉痹|乳痈|瘰疬|麻风|杨梅疮)")


def evaluate_index(index: dict, docs: dict, map_doc: dict) -> dict:
    """评估一个索引：anchors 召回（top5/20/100）+ 他科方占比（top5/20）。"""
    od = other_dept_regex()
    pairs = [(e["syndrome_id"], a) for e in map_doc["syndromes"]
             for a in (e.get("anchors") or [])]
    hits = {2: 0, 3: 0, 5: 0, 20: 0, 100: 0}
    for sid, a in pairs:
        names = [c["name"] for c in index["syndromes"][sid]["candidates"]]
        if a not in names:
            continue
        rank = names.index(a) + 1
        for k in hits:
            if rank <= k:
                hits[k] += 1
    other = {5: 0, 20: 0}
    slots = {5: 0, 20: 0}
    for sid, entry in index["syndromes"].items():
        for k in other:
            cs = entry["candidates"][:k]
            slots[k] += len(cs)
            other[k] += sum(1 for c in cs
                            if od.search((docs.get(c["name"]) or {}).get("function") or ""))
    total = len(pairs)
    return {
        "total": total,
        "hit2": hits[2], "hit3": hits[3], "hit5": hits[5],
        "hit20": hits[20], "hit100": hits[100],
        "other5_pct": 100 * other[5] / slots[5] if slots[5] else 0.0,
        "other20_pct": 100 * other[20] / slots[20] if slots[20] else 0.0,
    }


def main() -> int:
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    docs = {d["name"]: d for d in
            (json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip())}
    map_doc = json.loads(MAP.read_text(encoding="utf-8"))

    print(f"索引：准入池 {index['pool_size']} 首，top_n={index['top_n']}，"
          f"候选门槛 {index.get('candidate_gate')}")

    r = evaluate_index(index, docs, map_doc)
    total = r["total"]
    print(f"\nanchors 召回（{total} 个「证型-方」对）:")
    for k in (2, 3, 5, 20, 100):
        base = (f"（历史 top20 基线 {BASELINE['anchors_top20']}/{BASELINE['anchors_total']}）"
                if k == 20 else "")
        print(f"  top{k:<3d} {r['hit'+str(k)]:3d}/{total}  "
              f"{100*r['hit'+str(k)]/total:5.1f}% {base}")
    print("\n他科方占比:")
    for k in (5, 20):
        v = r[f"other{k}_pct"]
        base = f"（历史 {BASELINE['other_top5' if k == 5 else 'other_top20']}%）"
        print(f"  top{k:<3d} {v:5.2f}% {base}")

    print("\n未进入 top20 的 anchors:")
    for sid, entry in index["syndromes"].items():
        names = [c["name"] for c in entry["candidates"]]
        for d in entry.get("anchor_diag", []):
            if d.get("in_pool") and d["name"] in names and names.index(d["name"]) + 1 > 20:
                print(f"  {sid} {d['name'][:16]:<16} rank={names.index(d['name'])+1} "
                      f"| lex={d['lex_hits']} comp={d['comp']} sem={d['sem']}")

    ok = (r["hit20"] >= BASELINE["anchors_top20"]
          and r["other5_pct"] <= BASELINE["other_top5"] + 1.5)
    print("\n结论：" + ("召回提升且噪声未显著上升" if ok else "未达基线，需检查"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
