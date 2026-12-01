"""快照：``recall_atoms`` 的查询切分与加权排序。

SNAPSHOT 抄自 ``tcm_inference_backend@ee0ca18`` ``src/tcm_agent/tools/recall.py``，
2026-12-01。只取纯函数部分（``split_terms`` / ``rank_candidates`` 及其私有
helper），**不含** ``ToolSpec`` 注册与 ``handler``——那些是工具协议，与召回质量无关。

不要在这里改逻辑。上游变了要重新抄，见同目录 ``README.md``。
"""

from __future__ import annotations

import re
from typing import Any

from .shortlist import build as build_shortlist
from .shortlist import lex_scores, semantic_scores

_NON_WORD = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
# 分隔符：空格为主，兼容模型写成逗号/顿号/分号的情况。
_SEP = re.compile(r"[\s，,、;；/]+")


def split_terms(query: str) -> list[str]:
    """按分隔符切关键词。这是纯切分，不做任何语义处理。"""
    return [term for term in _SEP.split(query or "") if term]


def _compact(text: str) -> str:
    """去标点与空白，用于名称包含/顺序子序列判断。"""
    return _NON_WORD.sub("", text or "").lower()


def _ordered_subsequence(needle: str, haystack: str) -> bool:
    """needle 的每个字按顺序出现在 haystack 里即算命中（心…烦 → 心烦）。"""
    if len(needle) < 2:
        return False
    iterator = iter(haystack)
    return all(char in iterator for char in needle)


def _name_tier(query: str, name: str) -> int:
    if not query or not name:
        return 0
    if name in query or query in name:
        return 2
    return 1 if _ordered_subsequence(name, query) else 0


def rank_candidates(query: str, repo: Any, embedder: Any, top_k: int) -> list[dict]:
    """返回按综合匹配度降序的 ``[{atom_id, name, score}]``。

    分数 = 0.4*名称档 + 0.2*语义 + 0.15*BM25，天然分成互不重叠的四档：
    原样命中 ≥0.8、顺序命中 0.4–0.75、名称未命中 ≤0.35
    （仅语义 ≤0.2、仅字面 ≤0.15）。

    ``query`` 可含多个空格分隔的关键词：逐词召回后取并集，同一原子的
    语义分、字面分、名称档都取各词的最大值。单词查询与旧行为完全一致。
    """
    terms = split_terms(query) or [query]
    atoms = repo.atoms()
    by_name = {record["name"]: atom_id for atom_id, record in atoms.items()}

    names: list[str] = []
    seen: set[str] = set()
    semantic: dict[str, float] = {}
    lexical: dict[str, float] = {}
    compacts: list[str] = []

    for term in terms:
        for name in build_shortlist(term, repo, embedder):
            if name not in seen:
                seen.add(name)
                names.append(name)
        for name, value in semantic_scores(term, repo, embedder).items():
            if value > semantic.get(name, -1.0):
                semantic[name] = value
        for name, value in lex_scores(term, repo).items():
            if value > lexical.get(name, -1.0):
                lexical[name] = value
        compacts.append(_compact(term))

    scored: list[tuple[float, int, str, str]] = []
    for position, name in enumerate(names):
        compact_name = _compact(name)
        tier = max((_name_tier(cq, compact_name) for cq in compacts), default=0)
        value = min(
            1.0,
            0.4 * tier
            + 0.2 * max(0.0, semantic.get(name, 0.0))
            + 0.15 * lexical.get(name, 0.0),
        )
        scored.append((round(value, 4), position, by_name[name], name))

    scored.sort(key=lambda row: (-row[0], row[1]))
    return [
        {"atom_id": atom_id, "name": name, "score": score}
        for score, _position, atom_id, name in scored[:top_k]
    ]
