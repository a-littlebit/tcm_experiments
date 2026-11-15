"""症状归一：把三种输入统一成 SymptomHit[]。

三条输入路径
------------
1. 文本口语 —— 分层匹配（见下），带否定词保护
2. 点选     —— 直接给 atom_id
3. 多模态   —— 舌象/脉象模型给出 atom_id + confidence

文本层为什么分层
----------------
原先是对 525 条固定短语做纯子串最长匹配，插一个「也」、换个拟声词就漏，
实测 12 条真实口语句 9 条完全不出证型。但下游 `diagnose` 是**二值判定**，
假阳性的代价和真阳性一样大 —— 所以不能简单放宽，必须「分层召回 + 分层置信」：

    L1 精确匹配      conf 1.00   原文子串，最长优先不重叠
    L2 虚词剥离匹配  conf 0.90   剥掉「也/老是/有点儿」后精确命中，偏移映射回原文
    L3 字符模糊      conf 0.75   2-gram Dice + 端字护栏（首字与末字都必须命中）
    L4 正则模式      conf 0.90   诱因/时间/频次/程度/性质五类变体

模糊命中只是线索，`SymptomHit.is_confirmed` 为 False，不计入「确证原子」。

本模块为纯函数，不做 I/O。索引在首次调用时构建并缓存。
设计见 docs/superpowers/specs/2026-11-14-symptom-atom-matching-design.md。
"""

from __future__ import annotations

from .models import SymptomHit
from .store import Knowledge

# 否定词：命中位置前的窗口内出现则视为否定，丢弃该命中
NEGATIONS = ("不", "无", "未", "没", "非", "否认")
# 否定窗口长度。3 字太窄：「不是天天拉不出来」里「不」距目标 5 字，
# 「不是一直拉稀」隔 4 字，都会漏判成肯定。放宽到 6 字，
# 再用标点与转折词截断，避免把转折前的否定算到转折后的症状上。
NEG_WINDOW = 6
# 转折/肯定标记：出现在否定词与目标之间时，说明否定已被推翻
NEG_STOPS = ("就是", "只是", "而是", "但是", "可是", "不过", "反而", "但")

# 分句符：匹配不跨分句，避免「大便干，肚子痛」拼出一个不存在的长词
CLAUSE_SEPS = frozenset("，,。；;、！？!?\n\t 　")

# 虚词：剥离后再匹配。最长优先剥离，所以多字虚词要排在单字前面。
FILLERS = (
    "老是", "总是", "有点", "有点儿", "有些", "比较", "特别", "稍微",
    "这个", "那个", "感觉", "觉得", "好像", "大概", "其实", "就是", "只是",
    "也", "都", "挺", "很", "地", "得", "的", "还", "又", "就", "儿",
    "吧", "呢", "啊", "嘛", "呀",
)
_FILLERS_SORTED = tuple(sorted(FILLERS, key=len, reverse=True))

# 模糊阈值（dev 调优；holdout 只跑一次）
FUZZY_MIN = 0.75
# 窗口长度与候选词长度的最大差
FUZZY_LEN_SLACK = 2

CONF_EXACT = 1.0
CONF_DEFILLER = 0.90
CONF_PATTERN = 0.90
CONF_FUZZY = 0.75
CONF_LLM = 0.85

# 左邻字护栏：少数短词是高频词的子串，单纯子串匹配会误命中。
# 「口气」在「叹口气」「喘口气」「一口气」里都不是口臭，只有「口气重」才是。
TERM_LEFT_GUARD = {"口气": "叹喘一"}


def _negated(text: str, start: int) -> bool:
    """否定词只在同一分句内、且不越过转折或动词体标记时有效。

    三个必须处理的坑：
    1. 「排便不爽，总想拉拉不出」—— 前一分句的「不」不应否定后一分句，遇标点截断。
    2. 「睡不着心里烦」—— 「不」属于前一个动词，不应否定紧随其后的「心里烦」。
       因此命中前一个字若是体标记（着/了/过/的/地/得），否定不越过它。
    3. 「不是天天拉不出来」「不是一直拉稀」—— 否定词与目标之间隔着 4–5 个字，
       窗口太窄会漏判。所以窗口放到 6 字，再用标点与转折词截断，
       使「不是疼，是胀」里的「胀」不被否定（标点在中间）。
    """
    if start > 0 and text[start - 1] in "着了过的地得":
        return False
    window = text[max(0, start - NEG_WINDOW):start]
    for sep in ("，", ",", "。", "；", ";", "、"):
        if sep in window:
            window = window.rsplit(sep, 1)[1]
    for stop in NEG_STOPS:
        if stop in window:
            window = window.rsplit(stop, 1)[1]
    return any(n in window for n in NEGATIONS)


def _strip_fillers(text: str) -> tuple[str, list[int]]:
    """剥离虚词，返回 (新串, 新串每个字符在原文的下标)。

    不能用 `re.sub`：那会丢掉偏移映射，命中位置就回不到原文了。
    """
    out: list[str] = []
    pos: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        for f in _FILLERS_SORTED:
            if text.startswith(f, i):
                i += len(f)
                break
        else:
            out.append(text[i])
            pos.append(i)
            i += 1
    return "".join(out), pos


def _clauses(text: str) -> list[tuple[int, int]]:
    """按标点切分句，返回每句在原文中的 [start, end) 区间。"""
    out: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in CLAUSE_SEPS:
            if i > start:
                out.append((start, i))
            start = i + 1
    if start < len(text):
        out.append((start, len(text)))
    return out


def _bigrams(s: str) -> set[str]:
    if len(s) < 2:
        return {s}
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _dice(a: str, b: str) -> float:
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))


def _fuzzy_hit(seg_text: str, term: str, min_score: float) -> tuple[int, int, float] | None:
    """在分句里找 term 的近似出现。

    端字护栏是精度的关键：候选词的**首字与末字都必须命中**。
    没有它，`嘴里发`（残窗）会对上 `嘴里发干` 而误判成口干 —— 差异字恰好是判别字。
    """
    if len(term) < 2:
        return None
    best: tuple[int, int, float] | None = None
    starts = [i for i, ch in enumerate(seg_text) if ch == term[0]]
    if not starts:
        return None
    ends = [i for i, ch in enumerate(seg_text) if ch == term[-1]]
    if not ends:
        return None
    for a in starts:
        for b in ends:
            if b < a:
                continue
            length = b - a + 1
            if length < 2 or abs(length - len(term)) > FUZZY_LEN_SLACK:
                continue
            score = _dice(seg_text[a:b + 1], term)
            if score >= min_score and (best is None or score > best[2]):
                best = (a, b + 1, score)
    return best


def _top_bucket(bucket: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """只取同层置信度，避免把低置信度同义词一并计入（沿用原行为）。"""
    top = bucket[0][1]
    out = []
    for atom_id, conf in bucket:
        if conf != top:
            break
        out.append((atom_id, conf))
    return out


def from_text(text: str, kb: Knowledge) -> list[SymptomHit]:
    """从自由文本中抽取症状。分句 + 分层匹配，带否定词保护。"""
    index = kb.term_index
    terms = sorted(index, key=len, reverse=True)
    stripped_terms = []
    for term in terms:
        st, _ = _strip_fillers(term)
        if len(st) >= 2:
            stripped_terms.append((term, st))

    out: list[SymptomHit] = []
    taken: list[tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in taken)

    def blocked_by_longer(a: int, b: int) -> bool:
        """被更长的已占区间挡住才放弃。

        L2 要允许「饿了吧又不想吃」覆盖先命中的「不想吃」——
        更长的匹配是更完整的表述；而 L1 仍用严格非重叠，避免长词被拆碎。
        """
        n = b - a
        return any((not (b <= s or a >= e)) and (e - s) >= n for s, e in taken)

    def push(atom_id: str, conf: float, kind: str, raw: str, span: tuple[int, int]) -> None:
        out.append(SymptomHit(
            atom_id=atom_id,
            name=kb.atom(atom_id)["name"],
            source="text",
            confidence=conf,
            raw=raw,
            span=span,
            match=kind,
        ))

    def left_guarded(term: str, a: int) -> bool:
        g = TERM_LEFT_GUARD.get(term, "")
        return bool(g) and a > 0 and text[a - 1] in g

    for cs, ce in _clauses(text):
        clause = text[cs:ce]
        stripped, pos = _strip_fillers(clause)

        # ---- L1 精确匹配 ----
        for term in terms:
            start = 0
            while True:
                p = clause.find(term, start)
                if p < 0:
                    break
                start = p + len(term)
                a, b = cs + p, cs + p + len(term)
                if left_guarded(term, a) or overlaps(a, b) or _negated(text, a):
                    continue
                taken.append((a, b))
                for atom_id, _conf in _top_bucket(index[term]):
                    push(atom_id, CONF_EXACT, "exact", term, (a, b))

        if not stripped:
            continue

        # ---- L2 虚词剥离匹配 ----
        for term, st in stripped_terms:
            start = 0
            while True:
                p = stripped.find(st, start)
                if p < 0:
                    break
                start = p + len(st)
                a, b = cs + pos[p], cs + pos[p + len(st) - 1] + 1
                if left_guarded(term, a) or blocked_by_longer(a, b) or _negated(text, a):
                    continue
                taken.append((a, b))
                for atom_id, _conf in _top_bucket(index[term]):
                    push(atom_id, CONF_DEFILLER, "defiller", text[a:b], (a, b))

        # ---- L3 字符模糊 ----
        if kb.use_fuzzy:
            covered = [False] * len(stripped)
            for s, e in taken:
                for i in range(max(0, s - cs), min(len(stripped), e - cs)):
                    covered[i] = True
            if not all(covered):
                for term, st in stripped_terms:
                    hit = _fuzzy_hit(stripped, st, FUZZY_MIN)
                    if hit is None:
                        continue
                    p, q, _score = hit
                    if any(covered[p:q]):
                        continue
                    a, b = cs + pos[p], cs + pos[q - 1] + 1
                    if left_guarded(term, a) or overlaps(a, b) or _negated(text, a):
                        continue
                    taken.append((a, b))
                    for i in range(p, q):
                        covered[i] = True
                    for atom_id, _conf in _top_bucket(index[term]):
                        push(atom_id, CONF_FUZZY, "fuzzy", text[a:b], (a, b))

    # ---- L4 正则模式（对全文，允许跨逗号，因为修饰语常被逗号隔开）----
    # 不参与 `taken` 非重叠判定：模式命中是「结构证据」，与词面命中可以共存。
    # 否则「天不亮就拉」会被更早命中的「拉肚子」挡住，反而丢掉黎明泄泻。
    seen_atoms = {h.atom_id for h in out}
    for pattern, atom_id in kb.pattern_index:
        if atom_id in seen_atoms:
            continue
        for m in pattern.finditer(text):
            if m.start() == m.end():
                continue
            if _negated(text, m.start()):
                continue
            push(atom_id, CONF_PATTERN, "pattern", m.group(0), (m.start(), m.end()))
            seen_atoms.add(atom_id)
            break

    out.sort(key=lambda h: (h.span or (0, 0))[0])
    return out


def from_clicks(atom_ids: list[str], kb: Knowledge) -> list[SymptomHit]:
    out: list[SymptomHit] = []
    for a in atom_ids:
        if a not in kb.symptoms:
            raise KeyError(f"未知的 L1 症状 id：{a}")
        out.append(SymptomHit(atom_id=a, name=kb.atom(a)["name"], source="click",
                              confidence=1.0, match="click"))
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
            match="modality",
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
