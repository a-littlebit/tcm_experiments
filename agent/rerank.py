"""重排与双证据链装配。

指南推荐方来自 syndromes.json（权威），古籍同类方来自语料检索（佐证）。
两者不混排：指南方按证据等级排序在前，古籍方按检索得分排序在后。
"""

from __future__ import annotations

import re

from .models import FormulaCandidate, SymptomHit, SyndromeCandidate
from .retrieve import Corpus
from .store import Knowledge

W_CHANNEL = 0.45
W_SYNDROME_FIT = 0.35
W_AUTHORITY = 0.20

DOSAGE_TAIL = re.compile(
    r"[\s\d\.．,，]*[0-9０-９一二三四五六七八九十百半]+[\s\.．]*"
    r"(g|G|克|千克|两|钱|分|厘|斤|升|合|枚|片|个|只|具|条|寸|ml|毫升|撮|握|斗|升许)+.*$"
)
PAREN = re.compile(r"[（(][^）)]*[）)]")
SPLIT = re.compile(r"[、，,；;。\s]+")

EVIDENCE_ORDER = {"Ⅰ级": 0, "Ⅱ级": 1, "Ⅲ级": 2, "专家共识": 3, "": 4}
STRENGTH_ORDER = {"强推荐": 0, "弱推荐": 1, "": 2}

# 现代剂型与食疗方不适合作为「古籍同类方」推荐
MODERN_FORM = re.compile(r"(合剂|片|胶囊|颗粒|口服液|注射液|软胶囊|滴丸|喷雾剂|散剂|冲剂)$")
FOOD_FORM = re.compile(r"(粥|羹|糊|露|茶|糕|饼|面|饭|馒头|饮子?)$")
MIN_HERBS = 3


def parse_composition(raw: str) -> list[str]:
    """把古籍组成文本切成一味味药名。启发式，仅用于展示与安全校验。"""
    text = PAREN.sub("", raw or "")
    out: list[str] = []
    for chunk in SPLIT.split(text):
        name = DOSAGE_TAIL.sub("", chunk).strip(" 　.。")
        if not name or not (2 <= len(name) <= 8):
            continue
        if name in out:
            continue
        out.append(name)
    return out


def build_query(
    syndrome: SyndromeCandidate,
    hits: list[SymptomHit],
    kb: Knowledge,
    max_terms: int = 24,
) -> list[str]:
    """查询串 = 治法词 + 证型名 + 已命中症状术语 + 少量 L2 扩展。"""
    syn = next(s for s in kb.syndromes["syndromes"] if s["id"] == syndrome.syndrome_id)
    terms: list[str] = []

    for phrase in re.split(r"[，、；]", syn["treatment_principle"]):
        phrase = phrase.strip()
        if len(phrase) >= 2:
            terms.append(phrase)

    terms.append(syndrome.name.replace("证", "").replace("（弱）", ""))

    for ev in syndrome.evidence:
        if ev.satisfied:
            terms.append(ev.text.split("或")[0].strip())

    # 必须排序：set 的迭代顺序随 PYTHONHASHSEED 变化，会让 deduped[:max_terms]
    # 截到不同的词，BM25 结果跨进程不可复现（人工标注集对照侧曾因此漂移）。
    hit_atoms = sorted({h.atom_id for h in hits})
    for atom_id in hit_atoms:
        s = kb.atom(atom_id)
        terms.append(s["name"])
        terms.extend((s.get("l2_expansions") or [])[:2])

    seen: set[str] = set()
    deduped: list[str] = []
    for t in terms:
        t = t.strip()
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        deduped.append(t)
    return deduped[:max_terms]


def guideline_formulas(syndrome_id: str, kb: Knowledge) -> list[FormulaCandidate]:
    syn = next(s for s in kb.syndromes["syndromes"] if s["id"] == syndrome_id)
    out: list[FormulaCandidate] = []
    for f in syn["formulas"]:
        if f.get("type") != "汤剂":
            continue
        # enabled=False 的方不入候选：中成药走这条，剂量不全的汤剂也走这条
        if not f.get("enabled", True):
            continue
        out.append(FormulaCandidate(
            name=f["name"],
            source_kind="guideline",
            evidence_level=f.get("evidence", ""),
            strength=f.get("strength", ""),
            composition=list(f.get("composition") or []),
            modifications=list(f.get("modifications") or []),
            dosage=f.get("dosage", ""),
            course=f.get("course", ""),
            safety_note=f.get("safety_note", ""),
            applicability=f.get("applicability", ""),
            syndrome_id=syn["id"],
            syndrome_name=syn["name"],
        ))
    out.sort(key=lambda c: (
        EVIDENCE_ORDER.get(c.evidence_level, 4),
        STRENGTH_ORDER.get(c.strength, 2),
    ))
    return out


# 治法动作词表。古籍功效里写「疏肝」「和胃」，不写「疏肝泄热和胃」这样的长短语，
# 所以治法必须先拆成动作词再匹配，否则长短语永远命中不了。
TREATMENT_VOCAB = [
    "健脾", "补脾", "温脾", "醒脾", "运脾", "益气", "补中", "升阳", "举陷",
    "和胃", "降逆", "宽中", "消痞", "消胀", "除胀", "行气", "理气", "破气",
    "疏肝", "平肝", "清肝", "泻肝", "解郁", "舒肝", "柔肝",
    "清热", "泄热", "泻热", "泻火", "清化", "清热化湿",
    "化湿", "祛湿", "燥湿", "利湿", "渗湿", "芳香化湿",
    "温中", "散寒", "祛寒", "温胃", "回阳",
    "养阴", "滋阴", "益胃", "生津", "养胃", "润燥",
    "活血", "化瘀", "祛瘀", "行瘀", "通络", "止痛",
    "消食", "导滞", "化积", "消积", "和中", "安胃",
    "抑肝", "扶脾", "温补", "温肾", "润肠", "通便", "补气",
    "清肠", "滋阴", "涩肠", "止泻", "升提", "消痞", "降气",
]


def treatment_terms(syndrome_id: str, kb: Knowledge) -> list[str]:
    """治法的检索约束词。

    先把治法拆成动作词（疏肝/泄热/和胃），再做子串匹配——古籍功效文本用的是
    「疏肝和胃」这类短语，不会逐字出现「疏肝泄热和胃」。只拆不拼会漏，
    只拼不拆会一个都命中不了。
    """
    syn = next(s for s in kb.syndromes["syndromes"] if s["id"] == syndrome_id)
    raw = syn["treatment_principle"]
    terms: list[str] = []

    for phrase in re.split(r"[，、；]", raw):
        phrase = phrase.strip()
        if len(phrase) < 2:
            continue
        terms.append(phrase)                 # 原短语保留（命中更好）
        hits = [w for w in TREATMENT_VOCAB if w in phrase]
        terms.extend(hits)                   # 拆出的动作词

    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _ancient_from_index(
    index: dict,
    syndrome: SyndromeCandidate,
    kb: Knowledge,
    exclude: set[str],
    top_k: int,
) -> list[FormulaCandidate]:
    """从离线静态索引取候选（在线零依赖路径）。

    索引已做过剂型/药味粗筛；大毒药材过滤仍在这里执行，与规格 §5.1 一致。
    """
    entry = index["syndromes"].get(syndrome.syndrome_id)
    if not entry:
        return []
    out: list[FormulaCandidate] = []
    # 按索引原始顺序（total 降序）取，与图谱后端的 rank 升序保持一致；
    # 边上是否 strong 只影响图谱侧的「只查强映射」用法，不改变默认输出。
    for item in entry["candidates"]:
        name = item["name"]
        if name in exclude:
            continue
        if MODERN_FORM.search(name) or FOOD_FORM.search(name):
            continue
        comp = list(item["composition"])
        if len(comp) < MIN_HERBS:
            continue
        if any(
            (rec := kb.resolve_herb(h)) and int(rec.get("toxicity_level", 0)) >= 3
            for h in comp
        ):
            continue
        out.append(FormulaCandidate(
            name=name,
            source_kind="ancient",
            composition=comp,
            local_source=item.get("source", ""),
            local_usage=item.get("usage", ""),
            dosage=item.get("usage", ""),
            score=float(item["total"]),
            rank_reason=list(item["reasons"]),
            syndrome_id=syndrome.syndrome_id,
            syndrome_name=syndrome.name,
        ))
        if len(out) >= top_k:
            break
    return out


def rank_ancient(
    query_terms: list[str],
    syndrome: SyndromeCandidate,
    kb: Knowledge,
    corpus: Corpus,
    exclude: set[str],
    top_k: int = 2,
    pool: int = 60,
    trace: list[str] | None = None,
) -> list[FormulaCandidate]:
    """古籍同类方：优先查离线静态索引，缺失/过期则回退 BM25。

    静态索引由 etl/build_ancient_index.py 在离线侧构建，融合语义/BM25/组成三路分数。
    索引不可用时回退到原有的「治法词硬过滤 + BM25」路径，保证队友 clone 后
    没跑离线构建也能正常出结果。
    """
    # 图谱后端：直接按 MATCHES 关系 Cypher 检索，不读静态索引、不走 BM25。
    # 过滤与字段填充与 _ancient_from_index 完全一致，保证下游安全校验与等价 diff 不变。
    if getattr(kb, "_graph_backend", False):
        from .graph_kb import graph_ancient_candidates
        if trace is not None:
            trace.append("古籍方：使用图谱后端（MATCHES 关系 Cypher 检索）")
        out: list[FormulaCandidate] = []
        for item in graph_ancient_candidates(syndrome.syndrome_id):
            name = item["name"]
            if name in exclude:
                continue
            if MODERN_FORM.search(name) or FOOD_FORM.search(name):
                continue
            comp = list(item["composition"] or [])
            if len(comp) < MIN_HERBS:
                continue
            if any(
                (rec := kb.resolve_herb(h)) and int(rec.get("toxicity_level", 0)) >= 3
                for h in comp
            ):
                continue
            out.append(FormulaCandidate(
                name=name,
                source_kind="ancient",
                composition=comp,
                local_source=item.get("source", ""),
                local_usage=item.get("usage", ""),
                dosage=item.get("usage", ""),
                score=float(item["total"]),
                rank_reason=list(item["reasons"]),
                syndrome_id=syndrome.syndrome_id,
                syndrome_name=syndrome.name,
            ))
            if len(out) >= top_k:
                break
        if not out and trace is not None:
            trace.append("古籍方：图谱中该证型无可用候选，不凑数")
        return out

    from .ancient_index import load_index

    index, status = load_index()
    if index is not None:
        if trace is not None:
            trace.append("古籍方：使用离线静态索引（语义+词面+组成三路融合）")
        found = _ancient_from_index(index, syndrome, kb, exclude, top_k)
        if found:
            return found
        # 该证型无可用候选时不硬凑，也不回退（回退会给出更差的旧结果）
        if trace is not None:
            trace.append("古籍方：索引中该证型无可用候选，不凑数")
        return []
    if trace is not None:
        trace.append(f"古籍方：{status}")
    return _rank_ancient_bm25(query_terms, syndrome, kb, corpus, exclude, top_k, pool)


def _rank_ancient_bm25(
    query_terms: list[str],
    syndrome: SyndromeCandidate,
    kb: Knowledge,
    corpus: Corpus,
    exclude: set[str],
    top_k: int,
    pool: int,
) -> list[FormulaCandidate]:
    """原有 BM25 路径，仅在静态索引不可用时作为回退。

    三道过滤保证质量：必须命中至少一个治法词、必须有足够药味、排除现代剂型与食疗方。
    """
    must = treatment_terms(syndrome.syndrome_id, kb)
    # 治法词的判别力远高于症状词：重复计入以提高权重。
    # 「胃脘」这类词几乎每首脾胃方都有，无法区分方向；「温中散寒」才是。
    boosted = query_terms + must * 3
    raw = corpus.search(boosted, top_k=pool)
    if not raw:
        return []
    max_channel = max(s for _, s, _ in raw) or 1.0
    candidates: list[FormulaCandidate] = []

    for idx, score, matched in raw:
        doc = corpus.doc(idx)
        name = doc["name"]
        if name in exclude:
            continue
        # 治法必须出现在功效主治段（而非仅出现在方名或组成里），否则不是同类方
        if not any(t in doc["function"] for t in must):
            continue
        if MODERN_FORM.search(name) or FOOD_FORM.search(name):
            continue
        comp = parse_composition(doc["composition_raw"])
        if len(comp) < MIN_HERBS:
            continue
        # 含大毒药材的古方直接不进入候选（如虎挣散之马钱子），
        # 避免把明显不可用的方推到用户面前再由安全层拦掉
        if any(
            (rec := kb.resolve_herb(h)) and int(rec.get("toxicity_level", 0)) >= 3
            for h in comp
        ):
            continue

        channel = score / max_channel
        authority = float(doc.get("authority") or 0.6)
        fit = min(1.0, len(matched) / max(1, len(query_terms)) * 1.5)
        final = W_CHANNEL * channel + W_SYNDROME_FIT * fit + W_AUTHORITY * authority
        candidates.append(FormulaCandidate(
            name=name,
            source_kind="ancient",
            composition=comp,
            local_source=doc.get("source", ""),
            local_usage=doc.get("usage", ""),
            dosage=doc.get("usage", ""),
            score=round(final, 4),
            rank_reason=[
                f"检索得分 {channel:.2f}",
                f"术语覆盖 {fit:.2f}",
                f"来源权威度 {authority:.2f}",
            ],
            syndrome_id=syndrome.syndrome_id,
            syndrome_name=syndrome.name,
        ))

    candidates.sort(key=lambda c: -c.score)
    return candidates[:top_k]
