"""把 data/prescriptions.json 整理成检索语料。

处理内容
--------
1. 同方多版本聚合：一个方名取若干条 items，按「有用法、组成简短、未混入药理作用/各家论述」
   打分选代表版本，避免把综述性长文当成方剂正文。
   **同名异方例外**：网站把另一个方归到同一方名下时，纯按上述特征择优会选错
   （短而干净的异方常胜出）。knowledge/corpus_variant_corrections.json 给出
   人工判读的纠正项，优先按功效段特征词匹配，匹配不到再按 items 序号兜底。
2. ingredient 切段：仅保留组成段（首个换行前），去掉制法/炮制/性状等小节。
3. 标注来源权威度，供重排使用。
4. 不抽取药名：21k 方全量抽药名开销大，改为在重排命中后按需解析。

输出 .cache/corpus.jsonl（可重建，已 gitignore）。

运行
----
    uv run python etl/build_corpus.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "prescriptions.json"
OUT = ROOT / ".cache" / "corpus.jsonl"
CORRECTIONS_FILE = ROOT / "knowledge" / "corpus_variant_corrections.json"

# 来源权威度：药典 > 官修方书 > 名家方书 > 民间方
AUTHORITY_RULES = [
    (r"药典", 1.00),
    (r"太平惠民和剂局方|和剂局方|局方", 0.90),
    (r"圣济总录|圣惠|普济方|外台秘要|医宗金鉴|景岳全书|脾胃论|伤寒论|金匮", 0.82),
    (r"中医内科学|中医方剂|方剂学|诊疗|指南|共识", 0.88),
    (r"民间方|秘方|验方", 0.40),
]

SECTION_MARKERS = ("制法", "炮制", "性状", "药理作用", "备注", "规格", "贮藏",
                   "功能", "主治", "用法", "禁忌", "各家论述", "临床应用",
                   "摘录", "方解", "加减")


def authority(source: str) -> float:
    for pattern, score in AUTHORITY_RULES:
        if re.search(pattern, source or ""):
            return score
    return 0.60


def clean_ingredient(raw: str) -> str:
    """只保留组成段，切掉后续小节。"""
    text = raw or ""
    for marker in SECTION_MARKERS:
        for sep in (f"\n{marker}\n", f"\n{marker}", f" {marker}"):
            idx = text.find(sep)
            if idx > 0:
                text = text[:idx]
    # 首个换行之后通常是炮制说明
    text = text.split("\n")[0]
    return text.strip()


def _corrections() -> dict:
    if not CORRECTIONS_FILE.exists():
        return {}
    doc = json.loads(CORRECTIONS_FILE.read_text(encoding="utf-8"))
    return doc.get("corrections") or {}


def pick_item(items: list[dict], name: str = "", corrections: dict | None = None) -> dict | None:
    """同方多版本择优。命中同名异方纠正表时按纠正项选，否则走通用打分。

    纠正表优先按 ``match``（功效段特征词）匹配——源数据更新后仍能定位到正确版本；
    匹配不到再用 ``pick``（items 序号）兜底。两者都无则完全走原逻辑，
    不改变未列入方名的行为。
    """
    if name and corrections:
        c = corrections.get(name)
        if c:
            match = c.get("match")
            if match:
                for it in items:
                    if match in (it.get("function") or ""):
                        return it
            idx = c.get("pick")
            if isinstance(idx, int) and 0 <= idx < len(items):
                return items[idx]
    best, best_score = None, -1e9
    for it in items:
        ing_raw = it.get("ingredient") or ""
        if not ing_raw.strip():
            continue
        ing = clean_ingredient(ing_raw)
        if not ing:
            continue
        score = 0.0
        if it.get("usage"):
            score += 2.0
        if len(ing) <= 120:
            score += 1.0
        if "药理作用" in ing_raw or "各家论述" in ing_raw:
            score -= 5.0
        if len(ing) > 400:
            score -= 3.0
        # 偏好含剂量的写法
        if re.search(r"\d+\s*(克|g|钱|两|分)", ing):
            score += 1.0
        score -= len(ing) / 1000.0
        if score > best_score:
            best, best_score = it, score
    return best


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    corrections = _corrections()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_fixed = 0
    with OUT.open("w", encoding="utf-8") as fh:
        for p in data:
            n_in += 1
            items = p.get("items") or []
            it = pick_item(items, p.get("name", ""), corrections)
            if not it:
                continue
            if p.get("name") in corrections:
                n_fixed += 1
            rec = {
                "name": p["name"],
                "function": (it.get("function") or "").strip(),
                "composition_raw": clean_ingredient(it.get("ingredient") or ""),
                "usage": (it.get("usage") or "").strip()[:300],
                "source": (it.get("source") or "").split("\n")[0].strip(),
                "authority": authority(it.get("source") or ""),
                "variants": len(items),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1

    size_mb = OUT.stat().st_size / 1024 / 1024
    print(f"写入 {OUT.relative_to(ROOT)}  {size_mb:.1f} MB")
    print(f"  方剂 {n_in} -> 可用 {n_out}（跳过无组成 {n_in - n_out}）")
    print(f"  同名异方纠正命中 {n_fixed} 个（表内共 {len(corrections)} 个）")


if __name__ == "__main__":
    main()
