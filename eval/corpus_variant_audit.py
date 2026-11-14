"""同名异方审计：找出「代表版本选择」选错的方名。

    uv run python eval/corpus_variant_audit.py

原理：同一个方名下的多个版本，绝大多数是**同一方的历代应用/加减**（功效段主题
相近），少数是**同名异方**（完全不同的方被网站归到同一方名下）。若被选中的
版本与同组其他版本的功效段相似度显著低于组内其他版本，它大概率是同名异方。

输出 .tmp/corpus_variant_suspicious.json，并打印待人工判读清单。
"""
from __future__ import annotations

import json
import statistics
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from legacy_admission import legacy_parse_composition  # noqa: E402  (仅借用药名切分)

SRC = ROOT / "data" / "prescriptions.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"
OUT = ROOT / ".tmp" / "corpus_variant_suspicious.json"

# 参考词：出现在 anchors / 指南方 / 索引候选里的方名（这些的版本选错会直接影响检索）
def reference_names() -> set[str]:
    names: set[str] = set()
    syn = json.loads((ROOT / "knowledge" / "syndromes.json").read_text(encoding="utf-8"))
    for s in syn["syndromes"]:
        for f in s["formulas"]:
            names.add(f["name"])
    mp = json.loads((ROOT / "knowledge" / "syndrome_function_map.json").read_text(encoding="utf-8"))
    for e in mp["syndromes"]:
        names.update(e.get("anchors") or [])
    idx = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))
    for v in idx["syndromes"].values():
        names.update(c["name"] for c in v["candidates"])
    return names


def ngrams(s: str, n: int = 2) -> set[str]:
    t = re.sub(r"[\s，。；、,.;:：()（）]", "", s or "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    corpus = {json.loads(l)["name"]: json.loads(l)
              for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()}
    refs = reference_names()

    suspicious = []
    stats = {"multi": 0, "ref_multi": 0, "isolated": 0, "isolated_ref": 0}
    for p in data:
        items = [it for it in (p.get("items") or []) if (it.get("function") or "").strip()]
        if len(items) < 2:
            continue
        stats["multi"] += 1
        name = p["name"]
        is_ref = name in refs
        if is_ref:
            stats["ref_multi"] += 1
        grams = [ngrams(it.get("function") or "") for it in items]
        avg = []
        for i in range(len(items)):
            others = [jaccard(grams[i], grams[j]) for j in range(len(items)) if j != i]
            avg.append(sum(others) / len(others) if others else 0.0)
        cur = corpus.get(name)
        if not cur:
            continue
        # 找出语料里实际选中的是哪个版本（按 function 前缀匹配）
        sel = None
        for i, it in enumerate(items):
            if (it.get("function") or "").strip() == (cur.get("function") or "").strip():
                sel = i
                break
        if sel is None:
            continue
        others = avg[:sel] + avg[sel + 1:]
        others_avg = statistics.median(others) if others else 0.0
        if avg[sel] + 0.05 < others_avg:
            stats["isolated"] += 1
            if is_ref:
                stats["isolated_ref"] += 1
            suspicious.append({
                "name": name, "variants": len(items), "is_reference": is_ref,
                "selected_similarity": round(avg[sel], 3),
                "median_similarity": round(others_avg, 3),
                "selected_function": (items[sel].get("function") or "").strip()[:80],
                "selected_ingredient": (items[sel].get("ingredient") or "").strip()[:80],
                "candidates": [
                    {"function": (it.get("function") or "").strip()[:80],
                     "ingredient": (it.get("ingredient") or "").strip()[:80]}
                    for it in items[:12]
                ],
            })

    OUT.write_text(json.dumps(suspicious, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"多版本方名 {stats['multi']} 个（其中出现在 anchors/指南方/索引候选的 "
          f"{stats['ref_multi']} 个）")
    print(f"选中版本孤立（疑似同名异方）{stats['isolated']} 个，"
          f"其中受影响的 {stats['isolated_ref']} 个")
    print(f"\n受影响的疑似清单（{stats['isolated_ref']} 个）:")
    for s in sorted([x for x in suspicious if x["is_reference"]],
                    key=lambda x: x["median_similarity"] - x["selected_similarity"],
                    reverse=True)[:40]:
        print(f"  {s['name'][:16]:<16} 版本{s['variants']:<3d} "
              f"选中相似度{s['selected_similarity']:.3f} vs 组内中位{s['median_similarity']:.3f}")
        print(f"      现选: {s['selected_function'][:66]}")
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
