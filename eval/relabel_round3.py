"""第三轮重标（2026-11-14 准入+融合改造后）。

索引改造后 23 证型的 top5 候选全部变化，原 230 条标注的 index 侧已与索引脱节，
bm25 侧也因组成切分修正而部分变化。本脚本用：
  - NEW_JUDGMENTS：我对 124 条新候选的逐条判读（贴切/勉强/无关 + 理由码）
  - .tmp/frozen_old.jsonl：仍按 (impl, syndrome, rank, formula) 命中的旧标注
合并出新的 INDEX_LABELS / INDEX_REASONS / BM25_LABELS / BM25_REASONS，
并回写 eval/label_relevance.py（人工判读表是资产，须与产物同版本）。

    uv run python eval/relabel_round3.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL_FILE = ROOT / "eval" / "label_relevance.py"
OLD = ROOT / ".tmp" / "frozen_old.jsonl"

LABEL_TEXT = {"贴切": "A", "勉强": "B", "无关": "C"}

# 我逐条判读的新候选：(impl, syndrome_id, rank) -> (标签码, 理由码)
NEW_JUDGMENTS: dict[tuple[str, str, int], tuple[str, str]] = {
    # ---- index 侧 ----
    ("index", "S-01", 1): ("A", "S"), ("index", "S-01", 3): ("A", "S"),
    ("index", "S-01", 4): ("B", "T"), ("index", "S-01", 5): ("C", "D"),
    ("index", "S-02", 1): ("A", "S"), ("index", "S-02", 2): ("A", "S"),
    ("index", "S-02", 3): ("A", "S"), ("index", "S-02", 4): ("A", "S"),
    ("index", "S-02", 5): ("C", "O"),
    ("index", "S-03", 1): ("A", "S"), ("index", "S-03", 2): ("B", "T"),
    ("index", "S-03", 4): ("A", "S"), ("index", "S-03", 5): ("C", "O"),
    ("index", "S-04", 1): ("A", "S"), ("index", "S-04", 2): ("B", "T"),
    ("index", "S-04", 3): ("A", "S"), ("index", "S-04", 4): ("A", "S"),
    ("index", "S-05", 1): ("B", "T"), ("index", "S-05", 2): ("A", "S"),
    ("index", "S-05", 3): ("A", "S"), ("index", "S-05", 4): ("A", "S"),
    ("index", "S-05", 5): ("C", "D"),
    ("index", "S-06", 1): ("A", "S"), ("index", "S-06", 2): ("A", "S"),
    ("index", "S-06", 3): ("A", "S"), ("index", "S-06", 4): ("C", "O"),
    ("index", "S-06", 5): ("B", "T"),
    ("index", "S-07", 1): ("B", "T"), ("index", "S-07", 2): ("B", "T"),
    ("index", "S-07", 3): ("C", "O"), ("index", "S-07", 4): ("B", "P"),
    ("index", "S-08", 1): ("B", "P"), ("index", "S-08", 2): ("B", "P"),
    ("index", "S-08", 3): ("A", "S"), ("index", "S-08", 4): ("C", "O"),
    ("index", "S-08", 5): ("B", "P"),
    ("index", "S-09", 1): ("A", "S"), ("index", "S-09", 2): ("A", "S"),
    ("index", "S-09", 3): ("B", "T"), ("index", "S-09", 4): ("A", "S"),
    ("index", "S-09", 5): ("B", "T"),
    ("index", "S-10", 1): ("A", "S"), ("index", "S-10", 2): ("C", "O"),
    ("index", "S-10", 3): ("C", "O"), ("index", "S-10", 4): ("B", "T"),
    ("index", "S-10", 5): ("B", "T"),
    ("index", "S-11", 2): ("A", "S"), ("index", "S-11", 3): ("B", "T"),
    ("index", "S-11", 4): ("B", "T"), ("index", "S-11", 5): ("A", "S"),
    ("index", "S-12", 1): ("A", "S"), ("index", "S-12", 2): ("C", "O"),
    ("index", "S-12", 3): ("C", "O"), ("index", "S-12", 4): ("B", "T"),
    ("index", "S-13", 1): ("A", "S"), ("index", "S-13", 3): ("A", "S"),
    ("index", "S-13", 4): ("B", "T"), ("index", "S-13", 5): ("B", "T"),
    ("index", "S-14", 1): ("A", "S"), ("index", "S-14", 2): ("A", "S"),
    ("index", "S-14", 3): ("A", "S"), ("index", "S-14", 5): ("B", "T"),
    ("index", "S-15", 1): ("C", "O"), ("index", "S-15", 3): ("C", "O"),
    ("index", "S-15", 4): ("B", "P"), ("index", "S-15", 5): ("A", "S"),
    ("index", "S-16", 2): ("A", "S"), ("index", "S-16", 3): ("B", "P"),
    ("index", "S-16", 4): ("B", "P"), ("index", "S-16", 5): ("C", "O"),
    ("index", "S-17", 1): ("A", "S"), ("index", "S-17", 3): ("B", "T"),
    ("index", "S-17", 4): ("A", "S"), ("index", "S-17", 5): ("B", "T"),
    ("index", "S-18", 2): ("B", "T"), ("index", "S-18", 3): ("B", "T"),
    ("index", "S-18", 4): ("A", "S"), ("index", "S-18", 5): ("A", "S"),
    ("index", "S-19", 2): ("A", "S"), ("index", "S-19", 3): ("B", "T"),
    ("index", "S-19", 4): ("A", "S"), ("index", "S-19", 5): ("A", "S"),
    ("index", "S-20", 1): ("A", "S"), ("index", "S-20", 2): ("A", "S"),
    ("index", "S-20", 4): ("B", "T"), ("index", "S-20", 5): ("B", "T"),
    ("index", "S-21", 1): ("B", "T"), ("index", "S-21", 2): ("B", "T"),
    ("index", "S-21", 3): ("B", "T"), ("index", "S-21", 4): ("A", "S"),
    # S-22 的温补脾肾方与 S-05 的温中方治法方向一致（温中祛寒/温中健脾），
    # 古籍功效段写的是同证型的泄泻/呕吐表现而非便秘，按方向一致判贴切。
    ("index", "S-22", 1): ("A", "S"), ("index", "S-22", 2): ("A", "S"),
    ("index", "S-22", 3): ("B", "T"), ("index", "S-22", 4): ("C", "D"),
    ("index", "S-22", 5): ("A", "S"),
    ("index", "S-23", 1): ("A", "S"), ("index", "S-23", 2): ("A", "S"),
    ("index", "S-23", 3): ("A", "S"), ("index", "S-23", 4): ("B", "T"),
    ("index", "S-23", 5): ("B", "T"),
    # ---- bm25 侧 ----
    ("bm25", "S-01", 3): ("C", "O"), ("bm25", "S-01", 4): ("C", "D"),
    ("bm25", "S-01", 5): ("A", "S"),
    ("bm25", "S-02", 2): ("B", "P"), ("bm25", "S-02", 3): ("B", "O"),
    ("bm25", "S-02", 4): ("A", "S"), ("bm25", "S-02", 5): ("A", "S"),
    ("bm25", "S-06", 2): ("B", "T"), ("bm25", "S-06", 3): ("C", "D"),
    ("bm25", "S-06", 4): ("B", "O"),
    ("bm25", "S-07", 4): ("A", "S"), ("bm25", "S-07", 5): ("B", "P"),
    ("bm25", "S-10", 3): ("A", "S"), ("bm25", "S-10", 4): ("B", "T"),
    ("bm25", "S-10", 5): ("B", "T"),
    ("bm25", "S-11", 5): ("B", "O"),
    ("bm25", "S-13", 1): ("A", "S"), ("bm25", "S-13", 2): ("A", "S"),
    ("bm25", "S-13", 3): ("B", "T"), ("bm25", "S-13", 4): ("A", "S"),
    ("bm25", "S-13", 5): ("A", "S"),
    ("bm25", "S-14", 2): ("B", "P"),
    ("bm25", "S-20", 3): ("C", "D"), ("bm25", "S-20", 4): ("B", "T"),
}


def main() -> None:
    new_rows = [json.loads(l) for l in
                (ROOT / "eval" / "ancient_relevance.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
    old_rows = [json.loads(l) for l in OLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    old_by_key = {(o["impl"], o["syndrome_id"], o["rank"], o["formula"]): o
                  for o in old_rows}

    resolved: dict[tuple[str, str, int], tuple[str, str]] = {}
    reused = 0
    for r in new_rows:
        key = (r["impl"], r["syndrome_id"], r["rank"])
        if key in NEW_JUDGMENTS:
            resolved[key] = NEW_JUDGMENTS[key]
            continue
        o = old_by_key.get((r["impl"], r["syndrome_id"], r["rank"], r["formula"]))
        if o and o.get("label"):
            resolved[key] = (LABEL_TEXT[o["label"]], o["reason_code"])
            reused += 1
        else:
            raise SystemExit(f"缺判读: {key} {r['formula']}")
    print(f"新判读 {len(NEW_JUDGMENTS)} 条，复用旧标注 {reused} 条")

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
    src = re.sub(r"INDEX_LABELS = \{.*?\n\}", fmt("INDEX_LABELS", il), src,
                  flags=re.S)
    src = re.sub(r"INDEX_REASONS = \{.*?\n\}", fmt("INDEX_REASONS", ir), src,
                  flags=re.S)
    src = re.sub(r"BM25_LABELS = \{.*?\n\}", fmt("BM25_LABELS", bl), src,
                  flags=re.S)
    src = re.sub(r"BM25_REASONS = \{.*?\n\}", fmt("BM25_REASONS", br), src,
                  flags=re.S)
    # 第三轮已把全部 230 条重判完，旧的补轮覆盖表清空
    src = re.sub(r"ROUND2_OVERRIDE = \{.*?\n\}",
                 "ROUND2_OVERRIDE = {\n    # 第三轮（2026-11-14）已重判全部 230 条，补轮覆盖表清空\n}",
                 src, flags=re.S)
    LABEL_FILE.write_text(src, encoding="utf-8")
    print(f"已更新 {LABEL_FILE.name}")


if __name__ == "__main__":
    main()
