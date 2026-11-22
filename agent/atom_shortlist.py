"""短清单召回：把 69 个问诊原子裁到约 28 个，供 LLM 精排。

为什么需要它
------------
69 个原子的名称表约 590 字符，占 prompt 的一半。裁剪能省一半以上，
但**裁剪会变成下游的召回上限** —— 清单里没有的原子，LLM 再强也标不出来。
所以这里的唯一 KPI 是 recall，不是精度。

三路并集 + 一类常驻
------------------
实测（`eval/atom_extracting` 240 句，425 个标注原子）：

| 召回方式 | recall@10 | 说明 |
|---|---|---|
| 整句语义 | 0.824 | 一句话里多个主题时，句向量被最长分句带偏 |
| 分句语义 | 0.906 | 分句聚焦，是主要增益来源 |
| 整句字面 | 0.861 | 与语义失败的地方不同，并集后显著提升 |
| 三路并集 + 修饰常驻 | **0.988** | 平均 27.9 个 |

2026-11-22：字面通路由「2-gram + Dice」改为「段内 2-gram + BM25」，k 由 10 降到 8。
在 240 条独立集上 R@10 75.6%→81.4%、R@3 50.1%→54.9%，并集召回不变（394/397）。
分词 + BM25 反而更差（74.1~75.1%），故不引入 jieba。见 `eval/lexical_bm25_compare.py`。

- **分句语义**按子句各取 top5：`心里一烦` 与 `胃那块就堵` 关心的是不同原子。
- **修饰原子常驻**：`symptom_patterns.json` 里那 11 个（情志/遇冷/餐后/泻后痛减/喜温喜按…）
  是隐喻最容易触发、又最容易被语义召回漏掉的一类，数量少、代价低，全部常驻。
- 三路取并集而不是加权融合：两条通路的失败集合几乎不重叠，并集更稳且无需调权重。

依赖
----
`sentence-transformers` + bge-small-zh-v1.5（约 2GB）。**不可用时返回 None**，
调用方回退到全表 —— 宁可多花 token，不可少召回。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .store import KNOWLEDGE, Knowledge

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 分句语义：每个分句取几个
K_CLAUSE = 5
# 整句语义：取几个
K_SENT = 10
# 字面通路：取几个。2026-11-22 由 10 降到 8 —— 换成 BM25 后 R@8 已达 77.6%，
# 高于原 2-gram+Dice 的 R@10（75.6%），并集召回不变（394/397），
# 相当于每个 prompt 少两个候选。见 eval/lexical_bm25_compare.py。
K_LEX = 8

_PATTERNS = KNOWLEDGE / "symptom_patterns.json"

_VECS: dict[tuple[str, ...], tuple[list[str], list]] = {}


def _encoder():
    """惰性加载，交给 `agent.embed` 统一持有 —— 典籍语义召回也用同一个实例。"""
    from .embed import encoder  # noqa: PLC0415

    return encoder()


def _modifier_names(kb: Knowledge) -> list[str]:
    """修饰类原子（有正则模式的那批）。文件缺失时退化为空列表，不抛。"""
    if not _PATTERNS.exists():
        return []
    data = json.loads(_PATTERNS.read_text(encoding="utf-8"))
    ids = [p["atom"] for p in data.get("patterns", []) if "atom" in p]
    return [kb.atom(i)["name"] for i in ids if i in kb.symptoms]


def _atoms(kb: Knowledge) -> list[dict]:
    return [s for s in kb.l1["symptoms"] if s["id"].startswith("L1-S")]


def _sem_descriptor(atom: dict) -> str:
    """语义索引用的描述：名称 + 定义。

    不要往里塞口语词表 —— 实测把口语词拼进来会把向量拉糊（短清单召回
    从 0.988 掉到 0.969）。语义通路靠的是概念的语义位置，不是词表覆盖。
    """
    return f"{atom['name']}。{atom.get('definition') or ''}"


def _lex_parts(atom: dict) -> list[str]:
    """字面通路用的描述，按来源分段：名称、定义、口语说法各自独立。

    这里**不再把名称重复三次**：`_bigrams` 返回 set，重复的词对会被集合抹掉，
    「重复抬高权重」从未生效；唯一效果是制造跨段边界的噪声词对
    （`胃脘痞满 胃脘痞满` 会产出「满胃」这种谁都不会输入的组合）。
    真要做权重，应该在打分处做（分别算 Dice 再加权），而不是在这里堆字符串。
    """
    return [atom["name"], atom.get("definition") or "",
            *list(atom.get("colloquial") or [])]


# 切分符：标点与空白。2-gram 只在段内取，跨段不产生词对——
# 「胃 脘」里的「胃脘」是用户可能输入的，但「脘 痞」这种由拼接产生的词对
# 只会抬高分母、压低所有候选的分数，对排序没有任何信息量。
_SEPS = frozenset("，,。；;、！？!?\n\t 　（）()【】[]“”\"'：:")


def _segments(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch in _SEPS:
            if buf:
                out.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def _bigrams(text: str | list[str]) -> set[str]:
    """段内字符 2-gram 的并集；单字段不产生 gram。

    接受 str 或分段列表。分段之间不做拼接：`["舌淡", "舌质淡白"]`
    只产出「舌淡/舌质/质淡/淡白」，不会拼出跨段的「淡舌」。
    """
    parts = [text] if isinstance(text, str) else list(text)
    out: set[str] = set()
    for p in parts:
        for seg in _segments(p):
            if len(seg) >= 2:
                out |= {seg[i:i + 2] for i in range(len(seg) - 1)}
    return out


def _char_terms(parts: list[str]) -> list[str]:
    """段内 2-gram 的**词项序列**（保留重复，供 BM25 统计词频）。

    与 `_bigrams` 的区别是后者返回 set：Dice 只关心「有没有」，
    BM25 还需要「出现几次」与文档长度归一。
    """
    out: list[str] = []
    for p in parts:
        for seg in _segments(p):
            out += [seg[i:i + 2] for i in range(len(seg) - 1)]
    return out


class _BM25:
    """语料只有 69 篇的极简 BM25（k1=1.5, b=0.75）。

    为什么用字符 2-gram 当词项、而不是 jieba 分词：
    实测 240 条独立集上 R@10 —— 分词 BM25 74.1~75.1%、字符 BM25 **81.4%**、
    原 2-gram+Dice 75.6%。中文短句里分词错误会直接毁掉召回，字粒度更稳；
    BM25 相对 Dice 的增益来自 IDF 与长度归一，不需要额外依赖。
    """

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


_LEX_INDEX: dict[tuple[str, ...], tuple[list[str], _BM25]] = {}


def _lex_index(kb: Knowledge) -> tuple[list[str], _BM25]:
    atoms = _atoms(kb)
    key = tuple(s["name"] for s in atoms)
    if key not in _LEX_INDEX:
        docs = [_char_terms(_lex_parts(s)) for s in atoms]
        _LEX_INDEX[key] = (key, _BM25(docs))
    return _LEX_INDEX[key]


def lex_rank(text: str, kb: Knowledge, k: int = K_LEX) -> list[str]:
    """字面通路：段内字符 2-gram + BM25，返回前 k 个原子名。

    查询无 2-gram（全是单字）时返回空——让语义通路兜底，
    而不是在「所有分数都是 0」时随便取前 k 个。
    """
    q = _char_terms([text])
    if not q:
        return []
    names, bm = _lex_index(kb)
    scored = sorted(((bm.score(i, q), n) for i, n in enumerate(names)), reverse=True)
    return [n for _, n in scored[:k]]


def _dice(a: set[str], b: set[str]) -> float:
    """历史对照用（Dice 版字面通路）。生产已改用 BM25，见 `lex_rank`。"""
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def _vectors(kb: Knowledge):
    """原子向量只算一次（69 条，进程内缓存）。转成 list 以便不依赖 numpy。"""
    atoms = _atoms(kb)
    key = tuple(s["name"] for s in atoms)
    if key not in _VECS:
        enc = _encoder()
        _VECS[key] = (key, _as_lists(enc.encode([_sem_descriptor(s) for s in atoms],
                                                normalize_embeddings=True)))
    return _VECS[key]


def _as_lists(matrix) -> list[list[float]]:
    """兼容 numpy 数组与原生嵌套 list。"""
    if hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    return [[float(x) for x in row] for row in matrix]


def _top_k(names: list[str], mat: list[list[float]], vec: list[float], k: int) -> list[str]:
    """余弦相似度取 top-k。向量已归一化，点积即余弦。"""
    scored = [(sum(a * b for a, b in zip(row, vec)), i) for i, row in enumerate(mat)]
    scored.sort(reverse=True)
    return [names[i] for _, i in scored[:k]]


def _clauses(text: str) -> list[str]:
    seps = "，,。；;、！？!?\n\t 　"
    out, buf = [], []
    for ch in text:
        if ch in seps:
            if buf:
                out.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf))
    return out


def build(text: str, kb: Knowledge, encoder=None) -> list[str] | None:
    """返回短清单（名称，按 KB 顺序）。返回 None 表示召回不可用，调用方应回退全表。"""
    if not text:
        return None
    try:
        if encoder is None:
            names, mat = _vectors(kb)
            enc = _encoder()
        else:
            atoms = _atoms(kb)
            names = [s["name"] for s in atoms]
            mat = _as_lists(encoder.encode([_sem_descriptor(s) for s in atoms],
                                           normalize_embeddings=True))
            enc = encoder
    except Exception:  # 无 torch / 无模型 / 权重缺失
        return None

    order = {s["name"]: i for i, s in enumerate(_atoms(kb))}
    picked: set[str] = set(_modifier_names(kb))

    # 分句语义
    for c in _clauses(text):
        v = _as_lists(enc.encode([c], normalize_embeddings=True))[0]
        picked |= set(_top_k(names, mat, v, K_CLAUSE))

    # 整句语义
    v = _as_lists(enc.encode([text], normalize_embeddings=True))[0]
    picked |= set(_top_k(names, mat, v, K_SENT))

    # 整句字面（段内字符 2-gram + BM25）
    picked |= set(lex_rank(text, kb))

    return sorted(picked, key=lambda n: order[n])


def recall(gold: set[str], names: list[str], kb: Knowledge) -> float:
    """离线算短清单对标注原子的覆盖。评测用，不参与推理。"""
    picked = {kb.name_index[n] for n in names if n in kb.name_index}
    return len(gold & picked) / len(gold) if gold else 1.0
