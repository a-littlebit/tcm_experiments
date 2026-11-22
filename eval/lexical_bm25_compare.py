# -*- coding: utf-8 -*-
"""字面通路对比：字符 2-gram vs 分词 + BM25（仅评测，不改生产）。

回答一个问题：把 2-gram 换成 BM25，能不能在「同等召回」下把清单压得更小、
或把正确原子排得更靠前（top3/top5）。

指标只看召回，因为这条通路的职责是**提名**，不是判定：
    R@k = 金标准原子出现在该通路 top-k 的比例
并集指标 = 语义两路 + 修饰常驻 + 该字面通路，是否覆盖金标准。

    /d/workspace/env/miniconda3/envs/py310/python.exe eval/lexical_bm25_compare.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import jieba  # noqa: E402
except ImportError:  # 只有分词变体需要；没装也能跑字符级对比
    jieba = None

from agent import atom_shortlist as SL  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "atom_extracting" / "labeled_all.jsonl"
PUNCT = set("，,。；;、！？!?\n\t 　（）()【】[]“”\"'：:")
K_MAX = 10


class BM25:
    """极简 BM25（k1=1.5, b=0.75）。语料只有 69 篇，够用。"""

    def __init__(self, docs: list[list[str]]) -> None:
        self.docs = [Counter(d) for d in docs]
        self.N = len(docs)
        self.dl = [sum(c.values()) or 1 for c in self.docs]
        self.avgdl = sum(self.dl) / max(1, self.N)
        df: Counter[str] = Counter()
        for c in self.docs:
            df.update(c.keys())
        self.df = df
        self.k1, self.b = 1.5, 0.75

    def score(self, i: int, q: list[str]) -> float:
        c, dl, s = self.docs[i], self.dl[i], 0.0
        for t in q:
            f = c.get(t, 0)
            if not f:
                continue
            idf = math.log((self.N - self.df[t] + 0.5) / (self.df[t] + 0.5) + 1.0)
            s += idf * f * (self.k1 + 1) / (
                f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def tokens(text: str, search: bool) -> list[str]:
    if jieba is None:
        return []
    words = jieba.lcut_for_search(text) if search else jieba.lcut(text)
    out = []
    for w in words:
        w = w.strip()
        if not w or all(ch in PUNCT for ch in w):
            continue
        out.append(w)
    return out


def main() -> int:
    kb = load_knowledge()
    atoms = SL._atoms(kb)
    names, mat = SL._vectors(kb)
    enc = SL._encoder()
    rows = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]

    # BM25 文档：名称 + 定义 + 口语（与 2-gram 用同一份内容，只是换分词）
    docs_cut = [tokens(" ".join(SL._lex_parts(s)), search=False) for s in atoms]
    docs_search = [tokens(" ".join(SL._lex_parts(s)), search=True) for s in atoms]
    bm_cut, bm_search = BM25(docs_cut), BM25(docs_search)

    def bigram_top(text: str, k: int = K_MAX) -> list[str]:
        q = SL._bigrams(text)
        sc = sorted(((SL._dice(q, SL._bigrams(SL._lex_parts(s))), s["name"])
                     for s in atoms), reverse=True)
        return [n for _, n in sc[:k]]

    def char_tokens(x) -> list[str]:
        parts = [x] if isinstance(x, str) else list(x)
        out: list[str] = []
        for p in parts:
            for seg in SL._segments(p):
                out += [seg[i:i + 2] for i in range(len(seg) - 1)]
        return out

    def bm25_top_tokens(bm: BM25, q: list[str], k: int = K_MAX) -> list[str]:
        sc = sorted(((bm.score(i, q), s["name"]) for i, s in enumerate(atoms)), reverse=True)
        return [n for _, n in sc[:k]]

    def bm25_top(bm: BM25, text: str, search: bool, k: int = K_MAX) -> list[str]:
        q = tokens(text, search)
        sc = sorted(((bm.score(i, q), s["name"]) for i, s in enumerate(atoms)), reverse=True)
        return [n for _, n in sc[:k]]

    def semantic_base(text: str) -> set[str]:
        got: set[str] = set()
        for c in SL._clauses(text):
            v = SL._as_lists(enc.encode([c], normalize_embeddings=True))[0]
            got |= set(SL._top_k(names, mat, v, SL.K_CLAUSE))
        v = SL._as_lists(enc.encode([text], normalize_embeddings=True))[0]
        got |= set(SL._top_k(names, mat, v, SL.K_SENT))
        got |= set(SL._modifier_names(kb))
        return got

    bm_char = BM25([char_tokens(SL._lex_parts(s)) for s in atoms])

    channels = {
        "2-gram": lambda t: bigram_top(t),
        "BM25(精确分词)": lambda t: bm25_top(bm_cut, t, search=False),
        "BM25(搜索分词)": lambda t: bm25_top(bm_search, t, search=True),
        "BM25(字符 2-gram)": lambda t: bm25_top_tokens(bm_char, char_tokens(t)),
    }
    ks = (3, 5, 6, 7, 8, 10)
    recall = {name: {k: 0 for k in ks} for name in channels}
    union = {name: 0 for name in channels}
    union8 = 0
    gold_total = 0
    unique = {name: set() for name in channels}
    both = 0

    for r in rows:
        text = r["text"]
        gold = {kb.atom(a)["name"] for a in (r.get("atoms") or [])}
        gold_total += len(gold)
        base = semantic_base(text)
        tops = {name: fn(text) for name, fn in channels.items()}
        for name, top in tops.items():
            for k in ks:
                recall[name][k] += len(gold & set(top[:k]))
            union[name] += len(gold & (base | set(top)))
            if name == "BM25(字符 2-gram)":
                union8 += len(gold & (base | set(top[:8])))
        in_any = [a for a in gold if any(a in tops[n] for n in channels)]
        for a in in_any:
            hit = [n for n in channels if a in tops[n]]
            if len(hit) == 1:
                unique[hit[0]].add((r["id"], a))
            else:
                both += 1

    print(f"样本 {len(rows)} 条，金标准原子 {gold_total}\n")
    print("| 通路 | " + " | ".join(f"R@{k}" for k in ks) + " | 并集覆盖 |")
    print("|---" * (len(ks) + 2) + "|")
    for name in channels:
        r = recall[name]
        cells = " | ".join(f"{r[k]} ({r[k] / gold_total:.1%})" for k in ks)
        print(f"| {name} | {cells} | {union[name]}/{gold_total} "
              f"({union[name] / gold_total:.1%}) |")

    print(f"\nBM25(字符 2-gram) 取 top8 的并集覆盖：{union8}/{gold_total} "
          f"({union8 / gold_total:.1%})")

    print("\n独占命中（只有该通路召回的金标准原子数）：")
    for name in channels:
        print(f"  {name}: {len(unique[name])}")

    # 逐句差异：BM25 搜索分词 vs 2-gram
    diff = 0
    examples = []
    for r in rows:
        a, b = bigram_top(r["text"]), bm25_top(bm_search, r["text"], True)
        if set(a) != set(b):
            diff += 1
            if len(examples) < 5:
                examples.append((r["text" ], sorted(set(b) - set(a)), sorted(set(a) - set(b))))
    print(f"\ntop10 构成不同的句子：{diff}/{len(rows)}")
    for t, add, drop in examples:
        print(f"  {t}\n    BM25 新增 {add[:4]}\n    2-gram 独有 {drop[:4]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
