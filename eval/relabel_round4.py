"""第四轮重标（2026-11-14 修语料 / 同名异方纠正后）。

修语料后 23 证型的 top5 候选大幅变化（此前被同名异方挤掉的经典方回到前列），
第三轮的 230 条标注中 151 条仍按 (impl, syndrome, rank, formula) 命中、79 条需重判。

本脚本用：
  - NEW_JUDGMENTS：我对 79 条新候选的逐条判读（键含方名，避免同 rank 错配）
  - eval/ancient_relevance_round3.jsonl：第三轮冻结标注，仍命中的按原判读复用
合并出新的 INDEX_LABELS / INDEX_REASONS / BM25_LABELS / BM25_REASONS，
并回写 eval/label_relevance.py（人工判读表是资产，须与产物同版本）。

    uv run python eval/relabel_round4.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL_FILE = ROOT / "eval" / "label_relevance.py"
ROUND3 = ROOT / "eval" / "ancient_relevance_round3.jsonl"

LABEL_TEXT = {"贴切": "A", "勉强": "B", "无关": "C"}

# 第四轮新判读：键 = "impl:syndrome_id:rank:方名"
NEW_JUDGMENTS: dict[str, tuple[str, str]] = {
    # ---- index 侧 ----
    "index:S-01:1:黄连汤": ("A", "S"), "index:S-01:2:黄连白芍汤": ("A", "S"),
    "index:S-01:3:半夏泻心汤": ("A", "S"), "index:S-01:4:生姜泻心汤": ("A", "S"),
    "index:S-01:5:葛根黄芩黄连汤": ("B", "T"),
    "index:S-02:5:宽中降逆汤": ("B", "P"),
    "index:S-05:5:附子理中汤": ("A", "S"),
    "index:S-07:1:参苓白术散": ("A", "S"), "index:S-07:2:补中益气汤": ("A", "S"),
    "index:S-07:3:和胃平肝丸": ("B", "T"), "index:S-07:4:椒附圆": ("B", "P"),
    "index:S-07:5:平胃散": ("B", "P"),
    "index:S-10:2:黄连温胆汤": ("B", "T"), "index:S-10:3:金钗石斛圆": ("C", "O"),
    "index:S-10:4:金钗石斛丸": ("C", "O"), "index:S-10:5:加减小柴胡汤": ("B", "T"),
    "index:S-13:2:四君子汤": ("A", "S"), "index:S-13:3:香砂六君子丸": ("A", "S"),
    "index:S-13:4:和中丸": ("A", "S"), "index:S-13:5:半夏泻心汤": ("B", "T"),
    "index:S-14:2:黄连汤": ("B", "T"), "index:S-14:3:生姜泻心汤": ("A", "S"),
    "index:S-14:4:甘草泻心汤": ("A", "S"), "index:S-14:5:养胃进食丸": ("A", "S"),
    "index:S-17:1:四神丸": ("A", "S"), "index:S-17:3:附子理中圆": ("A", "S"),
    "index:S-17:4:党苓姜根汤": ("B", "T"), "index:S-17:5:并补两天丸": ("A", "S"),
    "index:S-18:4:参蛎三荷汤": ("B", "T"), "index:S-18:5:土茯苓通淋止痛汤": ("C", "O"),
    "index:S-20:3:济川煎": ("B", "T"), "index:S-20:4:冷秘汤": ("B", "T"),
    "index:S-20:5:润肠丸": ("B", "T"),
    "index:S-21:4:济川煎": ("B", "T"), "index:S-21:5:润肠丸": ("A", "S"),
    "index:S-22:1:济川煎": ("A", "S"), "index:S-22:2:加减附子理中汤": ("B", "T"),
    "index:S-22:3:附子理中丸": ("B", "T"), "index:S-22:4:右归丸": ("B", "T"),
    "index:S-22:5:麻子仁丸": ("C", "D"),
    "index:S-23:1:补中益气汤": ("A", "S"), "index:S-23:2:千金大养脾圆": ("A", "S"),
    "index:S-23:3:治中汤": ("A", "S"), "index:S-23:4:橘皮半夏汤": ("A", "S"),
    "index:S-23:5:新定拯阳理劳汤": ("B", "T"),
    # ---- bm25 侧 ----
    "bm25:S-01:2:香砂六君丸": ("C", "D"), "bm25:S-01:3:芩连半夏竹茹汤": ("B", "O"),
    "bm25:S-01:4:和解养胃汤": ("C", "O"), "bm25:S-01:5:人参健脾丸": ("C", "D"),
    "bm25:S-02:2:香砂六君丸": ("A", "S"), "bm25:S-02:3:导滞通经汤": ("B", "P"),
    "bm25:S-02:4:加减参苓白术散": ("B", "O"), "bm25:S-02:5:香砂六君子丸": ("A", "S"),
    "bm25:S-03:4:黄连汤": ("B", "T"), "bm25:S-03:5:疏肝解郁活血汤": ("B", "P"),
    "bm25:S-07:2:香砂六君丸": ("A", "S"), "bm25:S-07:3:参苓白术散": ("A", "S"),
    "bm25:S-07:4:芪芍芨草汤": ("A", "S"), "bm25:S-07:5:舒肝和胃丸": ("B", "T"),
    "bm25:S-13:1:香砂六君丸": ("A", "S"), "bm25:S-13:2:香砂六君子丸": ("A", "S"),
    "bm25:S-13:3:四君子丸": ("A", "S"), "bm25:S-13:4:半夏泻心汤": ("B", "T"),
    "bm25:S-13:5:新制橘皮竹茹汤": ("A", "S"),
    "bm25:S-14:2:甘草泻心汤加减方": ("A", "S"), "bm25:S-14:3:洁白丸": ("B", "P"),
    "bm25:S-20:2:济川煎": ("B", "T"), "bm25:S-20:3:五仁润肠丸": ("A", "S"),
    "bm25:S-20:4:冷秘汤": ("B", "T"), "bm25:S-20:5:梅仁汤": ("B", "T"),
    "bm25:S-21:4:济川煎": ("B", "T"), "bm25:S-21:5:五仁润肠丸": ("B", "T"),
    "bm25:S-22:1:济川煎": ("A", "S"), "bm25:S-22:2:麻仁润肠丸": ("C", "D"),
    "bm25:S-22:3:梅仁汤": ("B", "T"), "bm25:S-22:4:五仁润肠丸": ("C", "D"),
    "bm25:S-22:5:冷秘汤": ("A", "S"),
    "bm25:S-23:4:济川煎": ("C", "D"), "bm25:S-23:5:冷秘汤": ("C", "D"),
}


def main() -> None:
    new_rows = [json.loads(l) for l in
                (ROOT / "eval" / "ancient_relevance.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
    old_rows = [json.loads(l) for l in ROUND3.read_text(encoding="utf-8").splitlines()
                if l.strip()]
    old_by_key = {(o["impl"], o["syndrome_id"], o["rank"], o["formula"]): o
                  for o in old_rows}

    resolved: dict[tuple[str, str, int], tuple[str, str]] = {}
    reused = 0
    for r in new_rows:
        key = (r["impl"], r["syndrome_id"], r["rank"])
        full = f"{r['impl']}:{r['syndrome_id']}:{r['rank']}:{r['formula']}"
        if full in NEW_JUDGMENTS:
            resolved[key] = NEW_JUDGMENTS[full]
            continue
        o = old_by_key.get((r["impl"], r["syndrome_id"], r["rank"], r["formula"]))
        if o and o.get("label"):
            resolved[key] = (LABEL_TEXT[o["label"]], o["reason_code"])
            reused += 1
        else:
            raise SystemExit(f"缺判读: {full}")
    print(f"第四轮新判读 {len(NEW_JUDGMENTS)} 条，复用第三轮 {reused} 条")

    def table(impl: str) -> tuple[dict[str, str], dict[str, str]]:
        labels, reasons = {}, {}
        for sid in sorted({r["syndrome_id"] for r in new_rows}):
            ls, rs = [], []
            for rank in range(1, 6):
                code, why = resolved[(impl, sid, rank)]
                ls.append(code)
                rs.append(why)
            labels[sid] = "".join(ls)
            reasons[sid] = "|".join(rs)
        return labels, reasons

    il, ir = table("index")
    bl, br = table("bm25")

    def fmt(name: str, d: dict[str, str]) -> str:
        body = "\n".join(f'    "{k}": "{v}",' for k, v in d.items())
        return f"{name} = {{\n{body}\n}}"

    src = LABEL_FILE.read_text(encoding="utf-8")
    src = re.sub(r"INDEX_LABELS = \{.*?\n\}", fmt("INDEX_LABELS", il), src, flags=re.S)
    src = re.sub(r"INDEX_REASONS = \{.*?\n\}", fmt("INDEX_REASONS", ir), src, flags=re.S)
    src = re.sub(r"BM25_LABELS = \{.*?\n\}", fmt("BM25_LABELS", bl), src, flags=re.S)
    src = re.sub(r"BM25_REASONS = \{.*?\n\}", fmt("BM25_REASONS", br), src, flags=re.S)
    src = re.sub(r"ROUND2_OVERRIDE = \{.*?\n\}",
                 "ROUND2_OVERRIDE = {\n    # 第三、四轮已重判全部 230 条，补轮覆盖表清空\n}",
                 src, flags=re.S)
    LABEL_FILE.write_text(src, encoding="utf-8")
    print(f"已更新 {LABEL_FILE.name}")


if __name__ == "__main__":
    main()
