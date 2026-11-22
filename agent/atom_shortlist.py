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
from pathlib import Path

from .store import KNOWLEDGE, Knowledge

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 分句语义：每个分句取几个
K_CLAUSE = 5
# 整句语义 / 整句字面：各取几个
K_SENT = 10
# 字面通路的相似度下限。实测：加 0.10 的下限会让清单从 27.9 缩到 22.9、
# 召回从 0.988 掉到 0.955 —— 因为低分原子同样可能是正确答案，只是措辞完全不重合。
# 这一路本来就是「广撒网」通道，用 k 控制规模，不用阈值控制。
LEX_FLOOR = 0.0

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


def _dice(a: set[str], b: set[str]) -> float:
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

    # 整句字面（字符 2-gram）
    q = _bigrams(text)
    scored = []
    for s in _atoms(kb):
        score = _dice(q, _bigrams(_lex_parts(s)))
        if score >= LEX_FLOOR:
            scored.append((score, s["name"]))
    scored.sort(reverse=True)
    picked |= {n for _, n in scored[:K_SENT]}

    return sorted(picked, key=lambda n: order[n])


def recall(gold: set[str], names: list[str], kb: Knowledge) -> float:
    """离线算短清单对标注原子的覆盖。评测用，不参与推理。"""
    picked = {kb.name_index[n] for n in names if n in kb.name_index}
    return len(gold & picked) / len(gold) if gold else 1.0
