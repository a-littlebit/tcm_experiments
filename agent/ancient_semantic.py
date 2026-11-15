"""典籍语义召回：从患者描述直达功效段（与证型映射并行）。

为什么要有这一条路
------------------
证型映射路径（`rerank.rank_ancient`）只覆盖索引里落盘的 1,180 首（形态清洗池
14,835 首的 7.9%），且选方完全取决于"判成了哪个证型"。患者原话里没被原子承载
的信息（如「嘴里发黏」）在选方阶段已经消失。

三路召回，各有各的盲区（实测，见规格 §2）：

| 通路 | 强项 | 盲区 |
|---|---|---|
| 原话语义 | 未被原子覆盖的措辞 | 方向会反（虚寒例捞到「胃中实热」） |
| 扩写语义 | 语域对齐（口语 → 文言） | 被泛词拉偏（痞满 → 健脾类） |
| 词面命中 | 可解释、稳定、零模型依赖 | 文言与口语字面不重合 |

三路的失败集合不重叠，所以取并集而不是加权融合：并集更稳，且无需调权重。

本模块只回答"哪些方的功效段与这段描述相近"，**不判断对错**。
是否进最终结果由 `fusion` 决定。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .rerank import FOOD_FORM, MIN_HERBS, MODERN_FORM, treatment_terms
from .store import Knowledge

ROOT = Path(__file__).resolve().parent.parent
EMB_PATH = ROOT / ".cache" / "ancient_func_emb.npy"
META_PATH = ROOT / ".cache" / "ancient_func_meta.json"

K_SEM = 25           # 语义路取多少
K_LEX = 10           # 词面路取多少
DEFAULT_TOP_N = 30   # 合并后交给判定的上限
EXPANSION_CAP = 400  # 扩写串长度上限（字符）

SOURCES = {
    "corpus": ROOT / ".cache" / "corpus.jsonl",
    "syndromes": ROOT / "knowledge" / "syndromes.json",
    "l1_symptoms": ROOT / "knowledge" / "l1_symptoms.json",
    "syndrome_function_map": ROOT / "knowledge" / "syndrome_function_map.json",
}

_INDEX: tuple[object, dict] | None = None
# 缓存失败原因：一次评估会调数百次，不能每次都重读 5.7MB meta 再算哈希
_STATUS = ""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _fail(msg: str) -> tuple[None, None, str]:
    global _STATUS
    _STATUS = msg
    return None, None, msg


def load_index() -> tuple[object | None, dict | None, str]:
    """返回 (向量矩阵, meta, 状态)。不可用时前两项为 None，状态说明原因。"""
    global _INDEX
    if _INDEX is not None:
        return _INDEX[0], _INDEX[1], "ok"
    if _STATUS:
        return None, None, _STATUS
    if not EMB_PATH.exists() or not META_PATH.exists():
        return _fail("功效段索引不存在（未运行离线构建）")
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        return _fail("功效段索引不可用（无 numpy）")
    try:
        emb = np.load(EMB_PATH).astype("float32")
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception as exc:  # 文件损坏 / 格式不符
        return _fail(f"功效段索引读取失败（{type(exc).__name__}）")

    if emb.shape[0] != len(meta.get("rows") or []):
        return _fail("功效段索引与元数据行数不符，请重新构建")
    for key, path in SOURCES.items():
        if not path.exists():
            return _fail(f"源文件 {key} 缺失")
        if (meta.get("source_hashes") or {}).get(key) != digest(path):
            return _fail(f"{key} 已变更、功效段索引过期（请重跑离线构建）")

    _INDEX = (emb, meta)
    return emb, meta, "ok"


def build_queries(text: str, hits, top, kb: Knowledge) -> tuple[str, str]:
    """两路查询串。

    - 原话：逐字保留，不做任何改写 —— 它的价值恰恰在"词表覆盖不到的措辞"
    - 扩写：原话 + 原子正名 + l2 古籍同义词，用规范语把口语对齐到文言
      （`top` 参数保留给未来"按治法方向加权重"用，当前不参与构造）
    """
    _ = top
    terms: list[str] = []
    seen: set[str] = set()
    for h in hits:
        rec = kb.symptoms.get(h.atom_id)
        if not rec:
            continue
        for t in [rec["name"], *(rec.get("l2_expansions") or [])]:
            t = (t or "").strip()
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                terms.append(t)
    expanded = text + "。" + "，".join(terms)
    return text, expanded[:EXPANSION_CAP]


def filter_rows(rows: list[dict], kb: Knowledge) -> list[dict]:
    """形态/毒性/药味过滤 + 去重。

    与映射路径用同一套规则（`rerank` 的同名常量），不另立标准 ——
    否则"哪些方能出现"会随入口不同而变，评测无法归因。
    """
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for r in rows:
        name = r.get("name") or ""
        comp = list(r.get("composition") or [])
        if MODERN_FORM.search(name) or FOOD_FORM.search(name):
            continue
        if len(comp) < MIN_HERBS:
            continue
        if any((rec := kb.resolve_herb(h)) and int(rec.get("toxicity_level", 0)) >= 3
               for h in comp):
            continue
        key = (name, r.get("source") or "")
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def merge_routes(sem: list[dict], lex: list[dict], limit: int) -> list[dict]:
    """并集：语义序在前、词面序补后，按 (name, source) 去重。

    语义路是主序（它反映与描述的整体相近度），词面路只补语义漏掉的那部分。
    """
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for r in list(sem) + list(lex):
        key = (r.get("name") or "", r.get("source") or "")
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= limit:
            break
    return out


def _lex_terms(top, hits, kb: Knowledge) -> list[str]:
    """词面路的检索词：该证型治法动作词 + 命中原子正名。"""
    terms: list[str] = []
    if top is not None:
        terms.extend(treatment_terms(top.syndrome_id, kb))
    terms.extend(getattr(h, "name", str(h)) for h in hits)
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        t = (t or "").strip()
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def recall(text: str, hits, top, kb: Knowledge,
           top_n: int = DEFAULT_TOP_N) -> tuple[list[dict], str]:
    """三路召回 → 并集 → 过滤 → top_n。返回 (行, 状态)。

    任何一步不可用都返回 ([], 原因)，由调用方决定降级 —— 本函数不抛。
    """
    if not text:
        return [], "skip:no_text"
    emb, meta, status = load_index()
    if emb is None:
        return [], status
    try:
        from .embed import encode  # noqa: PLC0415
    except ImportError:
        return [], "skip:no_encoder"

    try:
        import numpy as np  # noqa: PLC0415

        raw_q, exp_q = build_queries(text, hits, top, kb)
        # 三路一起编码：bge 的 batch 开销几乎与条数无关
        vecs = encode([raw_q, exp_q])
        sim = np.maximum(vecs[0] @ emb.T, vecs[1] @ emb.T)
        sem_idx = np.argpartition(-sim, K_SEM)[: K_SEM]
        sem_idx = sem_idx[np.argsort(-sim[sem_idx])]
        sem = [{**meta["rows"][int(i)], "sem": float(sim[i])} for i in sem_idx]

        lex: list[dict] = []
        lex_terms = _lex_terms(top, hits, kb)
        if lex_terms:
            scored = [(sum(1 for t in lex_terms if t in (r["function"] or "")), i)
                      for i, r in enumerate(meta["rows"])]
            scored = [x for x in scored if x[0] > 0]
            scored.sort(key=lambda x: (-x[0], x[1]))
            lex = [{**meta["rows"][i], "lex": float(c)} for c, i in scored[:K_LEX]]
    except Exception as exc:  # 编码失败 / 内存不足
        return [], f"skip:error({type(exc).__name__})"

    merged = filter_rows(merge_routes(sem, lex, limit=top_n * 3), kb)[:top_n]
    return merged, f"ok:{len(merged)}"
