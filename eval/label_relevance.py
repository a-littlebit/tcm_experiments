"""古籍方人工标注结果（第一轮，逐条判读）。

判读标准（规格 §7，判读前用正反例对齐过）：
- 贴切 A：功效段治法方向与证型 treatment_principle 一致，且主治症候覆盖该证型主症
- 勉强 B：方向部分一致（同类方侧重不同 / 组成相近的同方加减 / 部分治法吻合）
- 无关 C：治法方向相反（虚寒↔清热、止泻↔通便）、明显他科、或现代中成药

理由分类码：
  S 治法方向与证型一致、主治吻合     T 同类方但侧重不同
  P 部分治法吻合                     D 治法方向相反
  O 明显他科（妇科/眼科/疮疡/皮肤科等） M 现代中成药
  W 同方加减/组成相近但主治有别       E 主治症候吻合但治法不明

运行：uv run python eval/label_relevance.py
产物直接写回 eval/ancient_relevance.jsonl 的 label / note 字段。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "ancient_relevance.jsonl"

ORDER = [f"S-{i:02d}" for i in range(1, 24)]

# 每证型 5 条，顺序为 rank 1..5。字符为 A/B/C，理由码用 | 分隔。
INDEX_LABELS = {
    "S-01": "AAABB", "S-02": "AABAA", "S-03": "BBAAC", "S-04": "AAABB",
    "S-05": "ACBBC", "S-06": "ABBAC", "S-07": "BAAAB", "S-08": "ABCCB",
    "S-09": "CBBAB", "S-10": "BBBCA", "S-11": "AABBB", "S-12": "ABBCB",
    "S-13": "BABAA", "S-14": "CABCC", "S-15": "ABBAA", "S-16": "ABABB",
    "S-17": "CABAA", "S-18": "AAAAC", "S-19": "BABAA", "S-20": "ABCAA",
    "S-21": "BBCBC", "S-22": "ABCBB", "S-23": "BBBAB",
}
BM25_LABELS = {
    "S-01": "ABCCC", "S-02": "ABCAC", "S-03": "BBBAA", "S-04": "ABBBA",
    "S-05": "ABBCC", "S-06": "ACCBB", "S-07": "CACAC", "S-08": "BBCCB",
    "S-09": "AACCB", "S-10": "BBCCC", "S-11": "ABACA", "S-12": "BBCCC",
    "S-13": "ACBBA", "S-14": "CCACC", "S-15": "BBCBC", "S-16": "CACCA",
    "S-17": "ACCBB", "S-18": "CBCCB", "S-19": "CCBAB", "S-20": "CACBA",
    "S-21": "ACBBC", "S-22": "CCCAC", "S-23": "CCCCC",
}

INDEX_REASONS = {
    "S-01": "S|S|S|T|E", "S-02": "S|S|P|S|W", "S-03": "P|P|S|S|D",
    "S-04": "S|S|S|P|P", "S-05": "S|D|P|P|O", "S-06": "S|P|P|S|D",
    "S-07": "P|S|S|S|P", "S-08": "S|P|O|D|T", "S-09": "D|T|T|S|P",
    "S-10": "P|P|P|D|S", "S-11": "S|S|P|P|P", "S-12": "S|P|P|O|P",
    "S-13": "P|S|P|S|S", "S-14": "D|S|P|O|D", "S-15": "S|P|P|S|S",
    "S-16": "S|P|S|P|P", "S-17": "D|S|P|S|S", "S-18": "S|S|S|S|O",
    "S-19": "P|S|P|S|S", "S-20": "S|T|D|W|S", "S-21": "P|T|D|P|D",
    "S-22": "S|P|D|P|P", "S-23": "P|P|P|S|P",
}
BM25_REASONS = {
    "S-01": "S|T|O|M|M", "S-02": "S|P|O|S|M", "S-03": "P|P|P|S|W",
    "S-04": "S|P|P|P|S", "S-05": "S|P|P|M|O", "S-06": "S|O|M|P|P",
    "S-07": "M|S|M|S|O", "S-08": "P|P|O|O|P", "S-09": "S|S|O|O|P",
    "S-10": "P|P|O|O|O", "S-11": "S|P|S|O|S", "S-12": "P|P|O|O|O",
    "S-13": "S|M|P|P|W", "S-14": "O|O|S|O|O", "S-15": "P|P|O|P|O",
    "S-16": "O|S|O|O|S", "S-17": "S|D|O|P|P", "S-18": "O|P|O|O|P",
    "S-19": "O|O|P|S|P", "S-20": "M|S|D|T|S", "S-21": "S|M|T|P|D",
    "S-22": "M|O|M|S|D", "S-23": "M|O|M|D|M",
}

CODE_TEXT = {
    "S": "治法方向与证型一致、主治症候吻合",
    "T": "同类方但侧重不同",
    "P": "部分治法吻合（缺另一半治法或症候）",
    "D": "治法方向相反（虚寒↔清热、止泻↔通便等）",
    "O": "明显他科（妇科/眼科/疮疡/皮肤科/现代病名）",
    "M": "现代中成药，不是古籍方",
    "W": "同方加减或组成相近，但主治有别",
    "E": "主治症候吻合但治法方向不明",
}
LABEL_TEXT = {"A": "贴切", "B": "勉强", "C": "无关"}

# 补轮（第二轮）：修复 anchors 未参与 s_comp、以及 anchors 未强制入池后，
# 候选发生变化的 73 条重新判读。键 = impl:sid:rank，值 = 标签码+理由码。
# 触发依据：第一轮 S-14 无关 3 条、S-21 贴切 0 条（规格 §7.2）。
ROUND2_OVERRIDE = {
    "index:S-01:5": "BT", "index:S-02:2": "AS", "index:S-02:4": "AS",
    "index:S-02:5": "AS", "index:S-03:4": "CD", "index:S-03:5": "AS",
    "index:S-04:1": "AS", "index:S-04:2": "AS", "index:S-04:3": "AS",
    "index:S-04:4": "AS", "index:S-04:5": "BP", "index:S-05:1": "CD",
    "index:S-05:2": "AS", "index:S-05:3": "CD", "index:S-05:4": "AS",
    "index:S-05:5": "BP", "index:S-07:1": "AS", "index:S-07:3": "AS",
    "index:S-07:4": "BP", "index:S-07:5": "AS", "index:S-08:2": "AS",
    "index:S-08:3": "BP", "index:S-08:4": "CO", "index:S-08:5": "CD",
    "index:S-11:3": "BP", "index:S-11:5": "AS", "index:S-12:4": "AS",
    "index:S-12:5": "CO", "index:S-13:4": "AS", "index:S-13:5": "AS",
    "index:S-14:2": "AS", "index:S-14:3": "AS", "index:S-14:4": "BP",
    "index:S-14:5": "BP", "index:S-17:3": "AS", "index:S-17:4": "BP",
    "index:S-18:2": "AS", "index:S-18:3": "AS", "index:S-18:4": "AS",
    "index:S-18:5": "BT", "index:S-19:2": "AS", "index:S-19:3": "AS",
    "index:S-19:4": "BP", "index:S-19:5": "AS", "index:S-21:1": "AS",
    "index:S-21:2": "BP", "index:S-21:3": "BT", "index:S-21:4": "CD",
    "index:S-21:5": "BP",
    "bm25:S-01:3": "BP", "bm25:S-01:4": "CO", "bm25:S-01:5": "CM",
    "bm25:S-02:2": "CO", "bm25:S-02:3": "BP", "bm25:S-02:4": "CM",
    "bm25:S-02:5": "BP", "bm25:S-06:5": "BP", "bm25:S-07:4": "CO",
    "bm25:S-07:5": "BP", "bm25:S-10:3": "CM", "bm25:S-10:4": "CO",
    "bm25:S-10:5": "BP", "bm25:S-13:1": "BP", "bm25:S-13:2": "AS",
    "bm25:S-13:3": "BP", "bm25:S-13:4": "AW", "bm25:S-13:5": "CM",
    "bm25:S-18:2": "CO", "bm25:S-18:3": "CO", "bm25:S-18:4": "BP",
    "bm25:S-18:5": "BP", "bm25:S-20:3": "BT", "bm25:S-20:4": "CD",
}


def main() -> None:
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        labels = INDEX_LABELS if r["impl"] == "index" else BM25_LABELS
        reasons = INDEX_REASONS if r["impl"] == "index" else BM25_REASONS
        sid, rank = r["syndrome_id"], r["rank"]
        if sid not in labels or rank > len(labels[sid]):
            raise SystemExit(f"缺标注: {r['impl']} {sid} rank={rank}")
        code = labels[sid][rank - 1]
        why = reasons[sid].split("|")[rank - 1]
        override = ROUND2_OVERRIDE.get(f"{r['impl']}:{sid}:{rank}")
        if override:
            code, why = override[0], override[1]
        r["label"] = LABEL_TEXT[code]
        r["note"] = CODE_TEXT[why]
        r["reason_code"] = why
        r["round"] = 2 if override else 1
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                   encoding="utf-8")

    from collections import Counter
    for impl in ("index", "bm25"):
        sub = [r for r in rows if r["impl"] == impl]
        c = Counter(r["label"] for r in sub)
        print(f"{impl:6s} 共 {len(sub)} 条 | 贴切 {c['贴切']} / 勉强 {c['勉强']} / "
              f"无关 {c['无关']} | 无关率 {c['无关']/len(sub):.1%}")
        # 覆盖率：有 ≥1 首贴切候选的证型数
        covered = len({r["syndrome_id"] for r in sub if r["label"] == "贴切"})
        print(f"       有贴切候选的证型 {covered}/23")


if __name__ == "__main__":
    main()
