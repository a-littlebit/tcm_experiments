"""症状归一：把三种输入统一成 SymptomHit[]。

三条输入路径
------------
1. 文本口语 —— 规则匹配（L1 正名 + 口语说法 + L2 术语），最长优先，带否定词保护
2. 点选     —— 直接给 atom_id
3. 多模态   —— 舌象/脉象模型给出 atom_id + confidence

本模块为纯函数，不做 I/O。索引在首次调用时构建并缓存。
"""

from __future__ import annotations

from .models import SymptomHit
from .store import Knowledge

# 否定词：命中位置前 3 字内出现则视为否定，丢弃该命中
NEGATIONS = ("不", "无", "未", "没", "非", "否认")


def _negated(text: str, start: int) -> bool:
    """否定词只在同一分句内有效。

    「排便不爽，总想拉拉不出」里前一个分句的「不」不应否定后一分句，
    否则整个命中会被误丢。因此遇到标点就截断窗口。
    """
    window = text[max(0, start - 3):start]
    for sep in ("，", ",", "。", "；", ";", "、"):
        if sep in window:
            window = window.rsplit(sep, 1)[1]
    return any(n in window for n in NEGATIONS)


def from_text(text: str, kb: Knowledge) -> list[SymptomHit]:
    """从自由文本中抽取症状。最长优先，不重叠匹配，带否定词保护。

    一个词可映射多个原子（如「苔黄厚腻」→ 苔黄 + 苔厚 + 苔腻），
    与《舌象标签对齐报告》"复合表述先展开再计票"的口径一致。
    """
    index = kb.term_index
    terms = sorted(index, key=len, reverse=True)
    taken: list[tuple[int, int]] = []
    out: list[SymptomHit] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in taken)

    for term in terms:
        start = 0
        while True:
            pos = text.find(term, start)
            if pos < 0:
                break
            end = pos + len(term)
            start = end
            if overlaps(pos, end):
                continue
            if _negated(text, pos):
                continue
            taken.append((pos, end))
            bucket = index[term]
            top_conf = bucket[0][1]
            for atom_id, conf in bucket:
                if conf != top_conf:
                    break  # 只取同层置信度，避免把低置信度同义词一并计入
                out.append(SymptomHit(
                    atom_id=atom_id,
                    name=kb.atom(atom_id)["name"],
                    source="text",
                    confidence=conf,
                    raw=term,
                    span=(pos, end),
                ))
    # 模式匹配：处理修饰类症状的变体表述
    for pattern, atom_id in kb.pattern_index:
        if atom_id in {h.atom_id for h in out}:
            continue
        for m in pattern.finditer(text):
            if overlaps(m.start(), m.end()):
                continue
            if _negated(text, m.start()):
                continue
            taken.append((m.start(), m.end()))
            out.append(SymptomHit(
                atom_id=atom_id,
                name=kb.atom(atom_id)["name"],
                source="text",
                confidence=0.9,
                raw=m.group(0),
                span=(m.start(), m.end()),
            ))
            break

    out.sort(key=lambda h: (h.span or (0, 0))[0])
    return out


def from_clicks(atom_ids: list[str], kb: Knowledge) -> list[SymptomHit]:
    out: list[SymptomHit] = []
    for a in atom_ids:
        if a not in kb.symptoms:
            raise KeyError(f"未知的 L1 症状 id：{a}")
        out.append(SymptomHit(atom_id=a, name=kb.atom(a)["name"], source="click", confidence=1.0))
    return out


def from_modalities(items: list[dict], kb: Knowledge) -> list[SymptomHit]:
    """items: [{atom_id, source: tongue|pulse, confidence}]"""
    out: list[SymptomHit] = []
    for it in items:
        a = it["atom_id"]
        if a not in kb.symptoms:
            raise KeyError(f"未知的 L1 症状 id：{a}")
        src = it.get("source")
        if src not in ("tongue", "pulse"):
            raise ValueError(f"多模态来源必须是 tongue 或 pulse，收到 {src!r}")
        out.append(SymptomHit(
            atom_id=a,
            name=kb.atom(a)["name"],
            source=src,  # type: ignore[arg-type]
            confidence=float(it.get("confidence", 1.0)),
        ))
    return out


def merge(hit_lists: list[list[SymptomHit]]) -> list[SymptomHit]:
    """合并并去重：同一 atom 保留置信度最高的一条。

    去重是必要的——患者既可能自己说"大便不成形"，又可能点选"便溏"，
    重复计入会让同一证据在打分时被算两次。
    """
    best: dict[str, SymptomHit] = {}
    for lst in hit_lists:
        for h in lst:
            cur = best.get(h.atom_id)
            if cur is None or h.confidence > cur.confidence:
                best[h.atom_id] = h
    return sorted(best.values(), key=lambda h: h.atom_id)


def normalize(
    text: str = "",
    clicked: list[str] | None = None,
    modality: list[dict] | None = None,
    kb: Knowledge | None = None,
) -> list[SymptomHit]:
    """统一入口。"""
    if kb is None:
        raise ValueError("必须传入 Knowledge")
    parts: list[list[SymptomHit]] = []
    if text:
        parts.append(from_text(text, kb))
    if clicked:
        parts.append(from_clicks(clicked, kb))
    if modality:
        parts.append(from_modalities(modality, kb))
    return merge(parts)
