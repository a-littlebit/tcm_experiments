"""古籍方剂检索（BM25）。

不引入向量数据库：20,989 条文档用线性扫描已足够快，且现场无部署风险。
词项级 postings 按需缓存，同一 term 只扫一遍语料。
"""

from __future__ import annotations

import json
import math
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / ".cache" / "corpus.jsonl"

K1 = 1.2
B = 0.75


class Corpus:
    def __init__(self, path: Path = CORPUS) -> None:
        self.path = path
        self._docs: list[dict] | None = None
        self._postings: dict[str, dict[int, int]] = {}
        self._df: dict[str, int] = {}

    @property
    def available(self) -> bool:
        return self.path.exists()

    @cached_property
    def docs(self) -> list[dict]:
        if self._docs is None:
            self._docs = []
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        self._docs.append(json.loads(line))
        return self._docs

    @cached_property
    def doc_texts(self) -> list[str]:
        return [f"{d['name']} {d['function']} {d['composition_raw']}" for d in self.docs]

    @cached_property
    def avg_len(self) -> float:
        lengths = [len(t) for t in self.doc_texts]
        return sum(lengths) / len(lengths) if lengths else 1.0

    def _postings_for(self, term: str) -> dict[int, int]:
        if term not in self._postings:
            post: dict[int, int] = {}
            for i, text in enumerate(self.doc_texts):
                tf = text.count(term)
                if tf:
                    post[i] = tf
            self._postings[term] = post
            self._df[term] = len(post)
        return self._postings[term]

    def idf(self, term: str) -> float:
        n = len(self.docs)
        df = self._df.get(term)
        if df is None:
            self._postings_for(term)
            df = self._df[term]
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, terms: list[str], top_k: int = 20) -> list[tuple[int, float, list[str]]]:
        """返回 [(doc_idx, score, matched_terms)]，按得分降序。"""
        if not self.available or not terms:
            return []
        scores: dict[int, float] = {}
        matched: dict[int, list[str]] = {}

        for term in terms:
            if len(term) < 2:
                continue
            post = self._postings_for(term)
            if not post:
                continue
            idf = self.idf(term)
            for idx, tf in post.items():
                dl = len(self.doc_texts[idx])
                denom = tf + K1 * (1 - B + B * dl / self.avg_len)
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (K1 + 1)) / denom
                matched.setdefault(idx, []).append(term)

        # 并列分数按 doc_idx 稳定排序，避免 dict 插入顺序（受查询词顺序影响）
        # 决定谁进 top_k；这是纯确定性修复，不改变非并列时的排序。
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(idx, round(score, 4), matched[idx]) for idx, score in ranked]

    def doc(self, idx: int) -> dict:
        return self.docs[idx]
