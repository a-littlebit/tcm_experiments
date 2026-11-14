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
    "S-01": "AAABC",
    "S-02": "AAAAC",
    "S-03": "ABAAC",
    "S-04": "ABAAB",
    "S-05": "BAAAC",
    "S-06": "AAACB",
    "S-07": "BBCBA",
    "S-08": "BBACB",
    "S-09": "AABAB",
    "S-10": "ACCBB",
    "S-11": "AABBA",
    "S-12": "ACCBC",
    "S-13": "AAABB",
    "S-14": "AAABB",
    "S-15": "CBCBA",
    "S-16": "AABBC",
    "S-17": "AABAB",
    "S-18": "ABBAA",
    "S-19": "BABAA",
    "S-20": "AACBB",
    "S-21": "BBBAB",
    "S-22": "AABCA",
    "S-23": "AAABB",
}
BM25_LABELS = {
    "S-01": "ABCCA",
    "S-02": "ABBAA",
    "S-03": "BBBAA",
    "S-04": "ABBBA",
    "S-05": "ABBCC",
    "S-06": "ABCBB",
    "S-07": "CACAB",
    "S-08": "BBCCB",
    "S-09": "AACCB",
    "S-10": "BBABB",
    "S-11": "ABACB",
    "S-12": "BBCCC",
    "S-13": "AABAA",
    "S-14": "CBACC",
    "S-15": "BBCBC",
    "S-16": "CACCA",
    "S-17": "ACCBB",
    "S-18": "CCCBB",
    "S-19": "CCBAB",
    "S-20": "CACBA",
    "S-21": "ACBBC",
    "S-22": "CCCAC",
    "S-23": "CCCCC",
}

INDEX_REASONS = {
    "S-01": "S|S|S|T|D",
    "S-02": "S|S|S|S|O",
    "S-03": "S|T|S|S|O",
    "S-04": "S|T|S|S|P",
    "S-05": "T|S|S|S|D",
    "S-06": "S|S|S|O|T",
    "S-07": "T|T|O|P|S",
    "S-08": "P|P|S|O|P",
    "S-09": "S|S|T|S|T",
    "S-10": "S|O|O|T|T",
    "S-11": "S|S|T|T|S",
    "S-12": "S|O|O|T|O",
    "S-13": "S|S|S|T|T",
    "S-14": "S|S|S|P|T",
    "S-15": "O|P|O|P|S",
    "S-16": "S|S|P|P|O",
    "S-17": "S|S|T|S|T",
    "S-18": "S|T|T|S|S",
    "S-19": "P|S|T|S|S",
    "S-20": "S|S|D|T|T",
    "S-21": "T|T|T|S|P",
    "S-22": "S|S|T|D|S",
    "S-23": "S|S|S|T|T",
}
BM25_REASONS = {
    "S-01": "S|T|O|D|S",
    "S-02": "S|P|O|S|S",
    "S-03": "P|P|P|S|W",
    "S-04": "S|P|P|P|S",
    "S-05": "S|P|P|M|O",
    "S-06": "S|T|D|O|P",
    "S-07": "M|S|M|S|P",
    "S-08": "P|P|O|O|P",
    "S-09": "S|S|O|O|P",
    "S-10": "P|P|S|T|T",
    "S-11": "S|P|S|O|O",
    "S-12": "P|P|O|O|O",
    "S-13": "S|S|T|S|S",
    "S-14": "O|P|S|O|O",
    "S-15": "P|P|O|P|O",
    "S-16": "O|S|O|O|S",
    "S-17": "S|D|O|P|P",
    "S-18": "O|O|O|P|P",
    "S-19": "O|O|P|S|P",
    "S-20": "M|S|D|T|S",
    "S-21": "S|M|T|P|D",
    "S-22": "M|O|M|S|D",
    "S-23": "M|O|M|D|M",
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
    # 第三轮（2026-11-14）已重判全部 230 条，补轮覆盖表清空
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
