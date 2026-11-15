"""典籍语义召回：从患者描述直达功效段（与证型映射并行）。

为什么要有这一条路
------------------
证型映射路径（`rerank.rank_ancient`）只覆盖索引里落盘的 1,180 首（形态清洗池
14,835 首的 7.9%），且选方完全取决于"判成了哪个证型"。患者原话里没被原子承载
的信息（如「嘴里发黏」）在选方阶段已经消失。

两路语义召回（实测，见规格 §2）：

| 通路 | 强项 | 盲区 |
|---|---|---|
| 原话语义 | 未被原子覆盖的措辞 | 方向会反（虚寒例捞到「胃中实热」） |
| 扩写语义 | 语域对齐（口语 → 文言） | 被泛词拉偏（痞满 → 健脾类） |

两路取逐元素最大值而不是加权融合：失败集合不重叠，取 max 更稳且无需调权重。

**词面路已于 2026-11-15 移除**（规格 §17）。它的词表取自已判出证型的治法词 +
命中原子正名，与离线索引 `s_lex` 通道同源；实测独有行 90.1% 都在映射索引里，
对"挖掘无强映射方"这一原始目标几乎没有增量，且它不读患者原话。
本模块的重点就是患者原本表述的语义，不是知识库词面的强匹配。

本模块只回答"哪些方的功效段与这段描述相近"，**不判断对错**。
是否进最终结果由 `fusion` 决定。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .rerank import FOOD_FORM, MIN_HERBS, MODERN_FORM
from .store import Knowledge

ROOT = Path(__file__).resolve().parent.parent
EMB_PATH = ROOT / ".cache" / "ancient_func_emb.npy"
META_PATH = ROOT / ".cache" / "ancient_func_meta.json"

DEFAULT_TOP_N = 30   # 交给判定的候选数（判定实际只取前 15，见 pipeline）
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


def recall(text: str, hits, top, kb: Knowledge,
           top_n: int = DEFAULT_TOP_N) -> tuple[list[dict], str]:
    """两路语义召回 → 形态/毒性过滤 → top_n。返回 (行, 状态)。

    任何一步不可用都返回 ([], 原因)，由调用方决定降级 —— 本函数不抛。
    `top` 仅为兼容调用方保留，不参与查询构造：语义路径不看证型。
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
        # 两条查询一起编码：bge 的 batch 开销几乎与条数无关
        vecs = encode([raw_q, exp_q])
        # 逐元素取 max = 两路并集，不加权：哪一路觉得像就算像
        sim = np.maximum(vecs[0] @ emb.T, vecs[1] @ emb.T)
        # 多取一些再过滤：现代剂型/毒性/药味不足会删掉一部分
        n_take = min(len(meta["rows"]), max(top_n * 3, 60))
        idx = np.argpartition(-sim, n_take - 1)[:n_take]
        idx = idx[np.argsort(-sim[idx])]
        rows = [{**meta["rows"][int(i)], "sem": float(sim[i])} for i in idx]
    except Exception as exc:  # 编码失败 / 内存不足
        return [], f"skip:error({type(exc).__name__})"

    kept = filter_rows(rows, kb)[:top_n]
    return kept, f"ok:{len(kept)}"
