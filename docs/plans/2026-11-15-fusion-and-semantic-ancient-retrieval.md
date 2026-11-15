# 典籍语义召回 + 融合仲裁 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 让典籍推荐多一条「患者描述 → 功效段」的并行召回路径（覆盖 1,180 → 14,835 首），并在最终融合处加一道 LLM 判定，决定候选方能否进入结果。

**Architecture:** 离线把形态清洗池的功效段编码成 float16 向量落盘；在线三路召回（原话语义 / 扩写语义 / 词面命中）取并集后过滤；一次 LLM 判定审「推理链是否站得住」与「每首方的方向」，一次 LLM 生成证型相关的健康建议。全部新逻辑在既有证据闸门之后，只增不删，判失败保守、生成失败回退模板。

**Tech Stack:** Python 3.10+、纯标准库为主；离线与语义召回用 `sentence-transformers`（bge-small-zh-v1.5）+ numpy；在线默认路径不引入新依赖（语义层不可用即回退）。

**规格：** `docs/superpowers/specs/2026-11-15-fusion-and-semantic-ancient-retrieval-design.md`

**总原则（贯穿所有任务）：**

1. 新路径只增不删——任何情况下不得减少映射路径已给出的候选。
2. 仲裁只能降级，不能反转证型。
3. 所有新增方与映射方同等待遇过 `check_formula`。
4. `--fusion` 默认关闭。所有既有基线（55 例、A/B/C/D）在关闭时逐字不变。

---

## Task 1: 抽出共享的向量编码器

**Files:**
- Create: `agent/embed.py`
- Modify: `agent/atom_shortlist.py:50-60`（`_encoder` 改为委托）
- Test: `tests/test_embed.py`

**Step 1: 写失败测试**

`tests/test_embed.py`：

```python
"""embed 只做一件事：进程内复用一个 bge 编码器。

没有 torch 的环境必须抛 ImportError 而不是返回 None——
调用方（atom_shortlist / ancient_semantic）靠捕获异常来判定"不可用"，
返回 None 会让它们以为编码成功但拿到空向量。
"""

from __future__ import annotations

import unittest

from agent import embed


class EmbedTest(unittest.TestCase):
    def test_model_name_is_pinned(self) -> None:
        self.assertEqual(embed.MODEL_NAME, "BAAI/bge-small-zh-v1.5")

    def test_encoder_is_singleton(self) -> None:
        """两次调用必须返回同一个对象，否则会重复加载 2GB 模型。"""
        try:
            a = embed.encoder()
        except ImportError:
            self.skipTest("无 sentence-transformers")
        b = embed.encoder()
        self.assertIs(a, b)


if __name__ == "__main__":
    unittest.main()
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_embed -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent.embed'`

**Step 3: 实现**

`agent/embed.py`：

```python
"""进程内共享的 bge 编码器。

短清单与典籍语义召回都要编码查询。各自持有一个 SentenceTransformer 会重复
加载同一份权重（约 2GB），在多进程或多次构造时尤其明显，故集中到这里。

不可用时抛 ImportError，由调用方捕获后回退——不要返回 None，
那会让调用方误以为编码成功。
"""

from __future__ import annotations

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

_ENC = None


def encoder():
    """惰性加载。不在模块顶层 import，避免没有 torch 的环境直接崩。"""
    global _ENC
    if _ENC is None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        _ENC = SentenceTransformer(MODEL_NAME, device="cpu")
    return _ENC


def encode(texts: list[str], normalize: bool = True):
    """批量编码。返回 numpy 数组（依赖由 sentence-transformers 带入）。"""
    return encoder().encode(texts, normalize_embeddings=normalize)
```

`agent/atom_shortlist.py` 里把 `_encoder` 换成委托（保留函数名，外部无需改）：

```python
def _encoder():
    """惰性加载。不在模块顶层 import，避免没有 torch 的环境直接崩。"""
    from .embed import encoder  # noqa: PLC0415

    return encoder()
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_embed -v`
Expected: PASS（无 torch 时 1 skipped）

再确认短清单没被破坏：
Run: `HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe -c "import sys;sys.path.insert(0,'.');from agent.atom_shortlist import build;from agent.store import load_knowledge;kb=load_knowledge();print(len(build('吃完就鼓包',kb)))"`
Expected: 打印一个 >0 的整数

**Step 5: 提交**

```bash
git add agent/embed.py agent/atom_shortlist.py tests/test_embed.py
git commit -m "refactor(embed): 抽出共享的 bge 编码器，供短清单与典籍语义召回复用"
```

---

## Task 2: 离线构建功效段向量索引

**Files:**
- Create: `etl/build_ancient_func_index.py`
- Test: 手动验收（脚本本身是离线工具，用断言代替单测——见 Step 4）

**Step 1: 写脚本**

`etl/build_ancient_func_index.py`：

```python
"""构建典籍功效段向量索引（离线侧，需 py310 + numpy + sentence-transformers）。

    HF_HUB_OFFLINE=1 D:/workspace/env/miniconda3/envs/py310/python.exe \
        etl/build_ancient_func_index.py

产物（均不入库、可重建）：
    .cache/ancient_func_emb.npy    (N, 512) float16
    .cache/ancient_func_meta.json  行号 → 方名/功效段/出处/组成 + source_hashes

只对**形态清洗后**的池编码：全库 20,989 首里混着大量他科方（小儿、咽喉、
翻胃），清洗后 14,835 首。清洗逻辑直接复用 build_ancient_index，
不复制一份词表——两份词表迟早会分叉。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / ".cache" / "corpus.jsonl"
MAP = ROOT / "knowledge" / "syndrome_function_map.json"
SYNDROMES = ROOT / "knowledge" / "syndromes.json"
L1 = ROOT / "knowledge" / "l1_symptoms.json"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
OUT_EMB = ROOT / ".cache" / "ancient_func_emb.npy"
OUT_META = ROOT / ".cache" / "ancient_func_meta.json"
VERSION = "1.0"

sys.path.insert(0, str(ROOT / "etl"))
import build_ancient_index as BAI  # noqa: E402  复用形态清洗，不复制词表


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def anchors() -> set[str]:
    data = json.loads(MAP.read_text(encoding="utf-8"))
    return {a for row in data.get("syndromes", []) for a in (row.get("anchors") or [])}


def main() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = [json.loads(line) for line in
            CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = BAI.build_clean_pool(docs, anchors())
    print(f"形态清洗后 {len(pool)} / {len(docs)} 首")

    rows = []
    for pos in pool:
        d = docs[pos]
        rows.append({
            "pos": pos,
            "name": d["name"],
            "function": (d.get("function") or "").strip(),
            "source": d.get("source", ""),
            "usage": d.get("usage", ""),
            "composition": BAI.parse_composition(d.get("composition_raw") or ""),
            "authority": float(d.get("authority") or 0.6),
        })

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    emb = model.encode([r["function"] for r in rows], batch_size=256,
                       normalize_embeddings=True, show_progress_bar=False)
    np.save(OUT_EMB, emb.astype("float16"))

    meta = {
        "version": VERSION,
        "model": MODEL_NAME,
        "rows": rows,
        "source_hashes": {
            "corpus": digest(CORPUS),
            "syndromes": digest(SYNDROMES),
            "l1_symptoms": digest(L1),
            "syndrome_function_map": digest(MAP),
            "builder": digest(Path(__file__).resolve()),
        },
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # 自检：向量数与元数据条数必须一致，否则在线会错位
    assert emb.shape[0] == len(rows), f"{emb.shape[0]} != {len(rows)}"
    assert all(r["function"] for r in rows), "存在空功效段"
    print(f"写出 {emb.shape} 到 {OUT_EMB.name}，{OUT_META.name} "
          f"{OUT_META.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
```

**Step 2: 运行**

Run: `HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_func_index.py`
Expected: 打印 `形态清洗后 14835 / 20989 首`，随后 `写出 (14835, 512) ...`，耗时约 40–60 秒

**Step 3: 校验体积与内容**

Run:
```bash
cd /d/workspace/src/tcm && uv run python -c "
import json; from pathlib import Path
m=json.loads(Path('.cache/ancient_func_meta.json').read_text(encoding='utf-8'))
print('rows',len(m['rows']),'| 首个',m['rows'][0]['name'],'|',m['rows'][0]['function'][:20])
print('emb',Path('.cache/ancient_func_emb.npy').stat().st_size/1e6,'MB')
"
```
Expected: `rows 14835`；emb 约 15.2 MB

**Step 4: 提交**

```bash
git add etl/build_ancient_func_index.py
git commit -m "feat(etl): 典籍功效段向量索引构建脚本（形态清洗池 14835 首）"
```

---

## Task 3: 在线召回模块

**Files:**
- Create: `agent/ancient_semantic.py`
- Test: `tests/test_ancient_semantic.py`

**Step 1: 写失败测试（纯逻辑部分，不需要向量）**

`tests/test_ancient_semantic.py`：

```python
"""语义召回的可测部分：查询构造、过滤、去重。

向量打分依赖 torch，放在 py310 环境单独验；这里只锁死"不依赖模型"的逻辑，
否则 CI 在 uv 环境会整体 skip，等于没有测试。
"""

from __future__ import annotations

import unittest

from agent.ancient_semantic import build_queries, filter_rows, merge_routes
from agent.models import SyndromeCandidate, SymptomHit
from agent.store import load_knowledge


def _hit(atom_id: str, name: str) -> SymptomHit:
    return SymptomHit(atom_id=atom_id, name=name, source="text", confidence=1.0,
                      match="exact")


class BuildQueriesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_raw_query_is_verbatim(self) -> None:
        """原话路必须逐字保留，不许做任何改写。"""
        text = "胃里老是胀鼓鼓的，吃完更明显"
        raw, expanded = build_queries(text, [], None, self.kb)
        self.assertEqual(raw, text)

    def test_expanded_query_contains_atom_and_classical_synonym(self) -> None:
        kb = self.kb
        hit = _hit("L1-S002", kb.atom("L1-S002")["name"])
        _, expanded = build_queries("肚子胀", [hit], None, kb)
        self.assertIn(kb.atom("L1-S002")["name"], expanded)
        l2 = kb.atom("L1-S002").get("l2_expansions") or []
        if l2:
            self.assertIn(l2[0], expanded)

    def test_expanded_query_has_cap(self) -> None:
        """扩写词不能无限膨胀，否则一次编码几万字。"""
        kb = self.kb
        hits = [_hit(a, kb.atom(a)["name"]) for a in list(kb.symptoms)[:40]]
        _, expanded = build_queries("x" * 10, hits, None, kb)
        self.assertLessEqual(len(expanded), 400)


class FilterRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_drops_modern_and_food_forms(self) -> None:
        rows = [
            {"name": "养胃颗粒", "composition": ["党参", "白术", "茯苓"]},
            {"name": "干姜粥", "composition": ["干姜", "大米", "水"]},
            {"name": "理中汤", "composition": ["人参", "干姜", "白术", "甘草"]},
        ]
        kept = [r["name"] for r in filter_rows(rows, self.kb)]
        self.assertEqual(kept, ["理中汤"])

    def test_drops_toxic_herbs(self) -> None:
        rows = [{"name": "某汤", "composition": ["马钱子", "甘草", "白术"]}]
        self.assertEqual(filter_rows(rows, self.kb), [])

    def test_drops_too_few_herbs(self) -> None:
        rows = [{"name": "单味方", "composition": ["甘草", "水"]}]
        self.assertEqual(filter_rows(rows, self.kb), [])

    def test_dedupes_same_name_and_source(self) -> None:
        rows = [
            {"name": "理中汤", "source": "《伤寒论》", "composition": ["a", "b", "c"]},
            {"name": "理中汤", "source": "《伤寒论》", "composition": ["a", "b", "c"]},
        ]
        self.assertEqual(len(filter_rows(rows, self.kb)), 1)


class MergeRoutesTest(unittest.TestCase):
    def test_union_keeps_order_and_dedupes(self) -> None:
        sem = [{"name": "A"}, {"name": "B"}]
        lex = [{"name": "B"}, {"name": "C"}]
        merged = merge_routes(sem, lex, limit=10)
        self.assertEqual([r["name"] for r in merged], ["A", "B", "C"])

    def test_limit_is_honored(self) -> None:
        sem = [{"name": str(i)} for i in range(5)]
        self.assertEqual(len(merge_routes(sem, [], limit=3)), 3)

    def test_semantic_order_wins_over_lexical(self) -> None:
        """语义路的排序是主序，词面路只补空缺，不能把语义首位挤下去。"""
        sem = [{"name": "A"}]
        lex = [{"name": "Z"}, {"name": "Y"}]
        self.assertEqual(merge_routes(sem, lex, limit=3)[0]["name"], "A")


if __name__ == "__main__":
    unittest.main()
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_ancient_semantic -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent.ancient_semantic'`

**Step 3: 实现**

`agent/ancient_semantic.py`：

```python
"""典籍语义召回：从患者描述直达功效段（与证型映射并行）。

为什么要有这一条路
------------------
证型映射路径（`rerank.rank_ancient`）只覆盖索引里落盘的 14,835 首中的 1,180 首，
且选方完全取决于"判成了哪个证型"。患者原话里没被原子承载的信息
（如「嘴里发黏」）在选方阶段已经消失。

三路召回，各有各的盲区（实测，见规格 §2）：

| 通路 | 强项 | 盲区 |
|---|---|---|
| 原话语义 | 未被原子覆盖的措辞 | 方向会反（虚寒例捞到「胃中实热」） |
| 扩写语义 | 语域对齐（口语→文言） | 被泛词拉偏（痞满→健脾类） |
| 词面命中 | 可解释、稳定 | 文言与口语字面不重合 |

所以取并集而不是加权融合：三路的失败集合不重叠，并集更稳且无需调权重。

本模块只回答"哪些方的功效段与这段描述相近"，不判断对错。
是否进最终结果由 `fusion` 决定。
"""

from __future__ import annotations

import json
from pathlib import Path

from .rerank import FOOD_FORM, MIN_HERBS, MODERN_FORM, treatment_terms
from .store import Knowledge

ROOT = Path(__file__).resolve().parent.parent
EMB_PATH = ROOT / ".cache" / "ancient_func_emb.npy"
META_PATH = ROOT / ".cache" / "ancient_func_meta.json"

K_SEM = 25          # 语义路取多少
K_LEX = 10          # 词面路取多少
DEFAULT_TOP_N = 30  # 合并后交给判定的上限
EXPANSION_CAP = 400  # 扩写串的长度上限（字符）

SOURCES = {
    "corpus": ROOT / ".cache" / "corpus.jsonl",
    "syndromes": ROOT / "knowledge" / "syndromes.json",
    "l1_symptoms": ROOT / "knowledge" / "l1_symptoms.json",
    "syndrome_function_map": ROOT / "knowledge" / "syndrome_function_map.json",
}

_INDEX: tuple[object, dict] | None = None
_STATUS = ""          # 缓存失败原因：一次 eval 会调几次百次，不能每次都重读 3MB meta


def _digest(path: Path) -> str:
    import hashlib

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

        emb = np.load(EMB_PATH).astype("float32")
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception as exc:  # 损坏 / 无 numpy
        return _fail(f"功效段索引不可用（{type(exc).__name__}）")

    if emb.shape[0] != len(meta.get("rows") or []):
        return _fail("功效段索引与元数据行数不符，请重新构建")
    for key, path in SOURCES.items():
        if not path.exists():
            return _fail(f"源文件 {key} 缺失")
        if (meta.get("source_hashes") or {}).get(key) != _digest(path):
            return _fail(f"{key} 已变更、功效段索引过期（请重跑离线构建）")

    _INDEX = (emb, meta)
    return emb, meta, "ok"


def build_queries(text: str, hits, top, kb: Knowledge) -> tuple[str, str]:
    """两路查询串。原话逐字保留，扩写串 = 原话 + 原子正名 + l2 古籍同义词。"""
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
    """形态/毒性/药味过滤 + 去重。与映射路径用同一套规则，不另立标准。"""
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
    """并集，语义序在前、词面序补后，按 (name, source) 去重。"""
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


def recall(text: str, hits, top, kb: Knowledge,
           top_n: int = DEFAULT_TOP_N) -> tuple[list[dict], str]:
    """三路召回 → 并集 → 过滤 → top_n。返回 (行, 状态)。

    任何一步不可用都返回 ([], 原因)，由调用方决定降级——本函数不抛。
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
        vecs = encode([raw_q, exp_q])
        sim = np.maximum(vecs[0] @ emb.T, vecs[1] @ emb.T)
        sem_idx = np.argpartition(-sim, K_SEM)[: K_SEM]
        sem_idx = sem_idx[np.argsort(-sim[sem_idx])]
        sem = [{**meta["rows"][int(i)], "sem": float(sim[i])} for i in sem_idx]

        lex_terms = _lex_terms(top, hits, kb)
        lex = []
        if lex_terms:
            scored = [(sum(1 for t in lex_terms if t in (r["function"] or "")), i)
                      for i, r in enumerate(meta["rows"])]
            scored = [x for x in scored if x[0] > 0]
            scored.sort(key=lambda x: (-x[0], x[1]))
            lex = [{**meta["rows"][i], "lex": float(c)} for c, i in scored[:K_LEX]]
    except Exception as exc:  # 编码失败 / 显存不足
        return [], f"skip:error({type(exc).__name__})"

    merged = filter_rows(merge_routes(sem, lex, limit=top_n * 3), kb)[:top_n]
    return merged, f"ok:{len(merged)}"


def _lex_terms(top, hits, kb: Knowledge) -> list[str]:
    """词面路的检索词：该证型治法动作词 + 命中原子正名。"""
    terms: list[str] = []
    if top is not None:
        terms.extend(treatment_terms(top.syndrome_id, kb))
    terms.extend(h.name for h in hits)
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        t = (t or "").strip()
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_ancient_semantic -v`
Expected: PASS（11 项）

**Step 5: 端到端验一次召回（需要 py310 + 已构建索引）**

Run:
```bash
cd /d/workspace/src/tcm && HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe -c "
import sys; sys.path.insert(0,'.')
from agent.store import load_knowledge
from agent.normalize import normalize
from agent.diagnose import diagnose
from agent.ancient_semantic import recall
kb=load_knowledge()
t='胃隐隐地疼，捂着热乎乎的能好些，一吃凉的就加重，手脚总是凉，还老吐清水'
h=normalize(text=t,kb=kb); top=diagnose(h,kb)[0]
rows,st=recall(t,h,top,kb)
print(st, len(rows))
for r in rows[:8]: print(' ',r['name'],'|',r['function'][:26],'| sim=%.3f'%r.get('sem',0))
"
```
Expected: `ok:30`，前 8 首里应出现 `理中汤` / `干姜粥` 一类温中方，不应出现 `大黄`/`黄连` 打头的攻清方

**Step 6: 提交**

```bash
git add agent/ancient_semantic.py tests/test_ancient_semantic.py
git commit -m "feat(ancient): 三路语义召回（原话/扩写/词面），与证型映射并行"
```

---

## Task 4: 数据契约

**Files:**
- Modify: `agent/models.py`（在 `CompositeHint` 后插入三个 dataclass，在 `DiagnosisResult` 加四个字段）
- Test: `tests/test_fusion.py`（本任务只写第一个用例）

**Step 1: 写失败测试**

`tests/test_fusion.py`：

```python
"""融合仲裁的校验层。全部离线可测（不调 LLM）。"""

from __future__ import annotations

import unittest

from agent.models import DiagnosisResult, FormulaVerdict, HealthAdvice, ReasoningAudit


class ContractTest(unittest.TestCase):
    def test_defaults(self) -> None:
        r = DiagnosisResult()
        self.assertEqual(r.semantic_formulas, [])
        self.assertEqual(r.verdicts, [])
        self.assertIsNone(r.audit)
        self.assertEqual(r.health_advice, [])

    def test_reasoning_audit_verdict_values(self) -> None:
        a = ReasoningAudit(verdict="invalid", weakest="遇冷加重", note="证据自相矛盾")
        self.assertEqual(a.verdict, "invalid")

    def test_formula_verdict_holds_basis(self) -> None:
        v = FormulaVerdict(name="理中汤", relevance="match", basis="温中散寒")
        self.assertEqual(v.syndrome_hint, "")

    def test_health_advice_requires_basis(self) -> None:
        a = HealthAdvice(text="少喝冰饮", basis="温中散寒")
        self.assertEqual(a.basis, "温中散寒")


if __name__ == "__main__":
    unittest.main()
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: FAIL — `ImportError: cannot import name 'FormulaVerdict'`

**Step 3: 实现**

在 `agent/models.py` 的 `CompositeHint` 之后插入：

```python
@dataclass(frozen=True)
class ReasoningAudit:
    """对推理链的复核结论。

    `verdict=invalid` 时按 C 档降级：不出方、转追问。`weakest` 必须是本次
    已识别原子之一（闭集校验），指向"若它不成立、结论就会翻转"的那一条。
    """

    verdict: Literal["valid", "weak", "invalid"]
    weakest: str = ""
    note: str = ""


@dataclass(frozen=True)
class FormulaVerdict:
    """对一首候选方的方向判定。

    `basis` 必须二选一：该证型治法的动作词，或该方功效段的原文子串。
    两者都不占，说明依据是编的（见规格 §7.1 第 4 道校验）。
    """

    name: str
    relevance: Literal["match", "opposite", "unrelated"]
    basis: str = ""
    syndrome_hint: str = ""
    syndrome_hint_tier: str = ""


@dataclass(frozen=True)
class HealthAdvice:
    """一条健康建议。`basis` 是该证型治法里的动作词，程序可校验。"""

    text: str
    basis: str = ""
```

`DiagnosisResult` 末尾追加：

```python
    # 语义召回的候选（未经判定）。只进不出：即使全部被拒，也不影响既有结果。
    semantic_formulas: list["FormulaRecommendation"] = field(default_factory=list)
    # 判定结论。status 为空表示未启用或失败，调用方据此判断是否降级。
    audit: ReasoningAudit | None = None
    verdicts: list[FormulaVerdict] = field(default_factory=list)
    fusion_status: str = ""
    # 证型相关的健康建议（校验过）。为空时 compose 回退到模板条款。
    health_advice: list[HealthAdvice] = field(default_factory=list)
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: PASS（4 项）

**Step 5: 提交**

```bash
git add agent/models.py tests/test_fusion.py
git commit -m "feat(models): 融合仲裁的数据契约（ReasoningAudit / FormulaVerdict / HealthAdvice）"
```

---

## Task 5: 判定层的校验（纯函数，不调 LLM）

**Files:**
- Create: `agent/fusion.py`
- Test: `tests/test_fusion.py`（追加 `ValidateJudgeTest`）

**Step 1: 写失败测试**

追加到 `tests/test_fusion.py`：

```python
from agent.fusion import validate_judge  # noqa: E402  放文件顶部亦可


class FakeTop:
    """最小可用的证型桩：只需要治法与名字。"""

    syndrome_id = "S-07"
    name = "脾胃虚寒证"


class ValidateJudgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.cands = [
            {"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛，自利不渴"},
            {"name": "大黄甘草汤", "function": "胃肠积热，食已即吐，大便秘结"},
        ]
        cls.top = FakeTop()

    def _run(self, payload, hits=("遇冷加重",)):
        return validate_judge(payload, self.cands, self.top, self.kb, set(hits))

    def test_accepts_well_formed(self) -> None:
        raw = {"reasoning": {"verdict": "valid", "weakest": "遇冷加重", "note": "证据一致"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "温中散寒"}]}
        out = self._run(raw)
        self.assertIsNotNone(out)
        self.assertEqual(out.audit.verdict, "valid")
        self.assertEqual(out.verdicts[0].name, "理中汤")
        self.assertEqual(out.verdicts[0].relevance, "match")

    def test_bad_verdict_drops_everything(self) -> None:
        raw = {"reasoning": {"verdict": "挺有道理"}, "formulas": []}
        self.assertIsNone(self._run(raw))

    def test_weakest_must_be_a_real_atom(self) -> None:
        raw = {"reasoning": {"verdict": "weak", "weakest": "编造的症状"}, "formulas": []}
        out = self._run(raw)
        self.assertEqual(out.audit.weakest, "")

    def test_index_out_of_range_is_dropped(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 9, "relevance": "match", "basis": "温中散寒"}]}
        self.assertEqual(self._run(raw).verdicts, [])

    def test_basis_must_be_treatment_or_function_substring(self) -> None:
        """依据既不是治法词、也不是功效段原文 → 降为 unrelated。"""
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "我觉得合适"}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "unrelated")

    def test_basis_from_function_text_is_accepted(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 2, "relevance": "opposite", "basis": "胃肠积热"}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "opposite")

    def test_hint_outside_closed_set_is_cleared(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 1, "relevance": "match", "basis": "温中散寒",
                             "hint": "S-99"}]}
        self.assertEqual(self._run(raw).verdicts[0].syndrome_hint, "")

    def test_unrelated_accepts_empty_basis(self) -> None:
        raw = {"reasoning": {"verdict": "valid"},
               "formulas": [{"i": 2, "relevance": "unrelated", "basis": ""}]}
        self.assertEqual(self._run(raw).verdicts[0].relevance, "unrelated")
```

文件顶部补 `from agent.store import load_knowledge`。

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'agent.fusion'`

**Step 3: 实现**

`agent/fusion.py`（本任务只写常量、`_treatment_actions`、`validate_judge`、`FusionOutcome`）：

```python
"""最终融合的 LLM 仲裁：审推理链、审方剂方向、写健康建议。

三层职责，但只有两处 LLM 调用：
    judge()   判定：推理有效性 + 每首候选的方向（1 次调用）
    advise()  生成：证型相关的健康建议（1 次调用，失败回退模板）

为什么拆两次：失败语义不同。判定失败要保守（不加任何新方），生成失败可回退
（用原来的 4 条模板条款）。混在一次调用里，"写文案"出错会连带"能不能出方"。

本模块不做的事：不改证型（只提示）、不选方（只判定）、不碰安全校验
（`check_formula` 由 pipeline 照常执行）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import LLMConfig, LLMError, chat
from .models import FormulaVerdict, ReasoningAudit
from .rerank import TREATMENT_VOCAB
from .store import Knowledge

VERDICTS = {"valid", "weak", "invalid"}
RELEVANCE = {"match", "opposite", "unrelated"}


@dataclass
class FusionOutcome:
    audit: ReasoningAudit
    verdicts: list[FormulaVerdict] = field(default_factory=list)


def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _treatment_actions(top, kb: Knowledge) -> list[str]:
    """该证型治法的动作词（拆分后的），用于 `basis` 校验。"""
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not syn:
        return []
    out: list[str] = []
    for phrase in re.split(r"[，、；]", syn["treatment_principle"]):
        phrase = phrase.strip()
        if len(phrase) >= 2:
            out.append(phrase)
            out.extend(w for w in TREATMENT_VOCAB if w in phrase)
    seen: set[str] = set()
    return [t for t in out if not (t in seen or seen.add(t))]


def validate_judge(raw: dict, candidates: list[dict], top, kb: Knowledge,
                   atom_names: set[str]) -> FusionOutcome | None:
    """五道校验。任何结构性错误返回 None（调用方按"判定失败"处理）。

    校验：
      1 verdict 在三值闭集内
      2 weakest 必须是本次已识别原子之一
      3 i 在候选编号范围内
      4 basis 必须是治法动作词 或 该方功效段原文子串，否则降 unrelated
      5 hint 在 23 证型闭集内
    """
    if not isinstance(raw, dict):
        return None
    reasoning = raw.get("reasoning") or {}
    verdict = str(reasoning.get("verdict", "")).strip()
    if verdict not in VERDICTS:
        return None

    weakest = str(reasoning.get("weakest", "") or "").strip()
    if weakest not in atom_names:
        weakest = ""
    audit = ReasoningAudit(verdict=verdict, weakest=weakest,
                           note=str(reasoning.get("note", "") or "")[:40])

    actions = _treatment_actions(top, kb)
    syndrome_ids = {s["id"] for s in kb.syndromes["syndromes"]}
    verdicts: list[FormulaVerdict] = []
    for item in raw.get("formulas") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("i", 0))
        except (TypeError, ValueError):
            continue
        if not (1 <= idx <= len(candidates)):
            continue
        cand = candidates[idx - 1]
        relevance = str(item.get("relevance", "")).strip()
        if relevance not in RELEVANCE:
            continue
        basis = str(item.get("basis", "") or "").strip()
        if relevance != "unrelated" and basis:
            ok = any(a in basis for a in actions) or basis in (cand.get("function") or "")
            if not ok:
                relevance = "unrelated"
        elif relevance != "unrelated" and not basis:
            relevance = "unrelated"
        hint = str(item.get("hint", "") or "").strip()
        if hint not in syndrome_ids:
            hint = ""
        verdicts.append(FormulaVerdict(name=cand.get("name", ""), relevance=relevance,
                                       basis=basis, syndrome_hint=hint))
    return FusionOutcome(audit=audit, verdicts=verdicts)
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: PASS（12 项）

**Step 5: 提交**

```bash
git add agent/fusion.py tests/test_fusion.py
git commit -m "feat(fusion): 判定层的五道校验（依据必须指向治法或功效原文）"
```

---

## Task 6: 判定调用与提名裁定

**Files:**
- Modify: `agent/fusion.py`（追加 `judge`、`_judge_prompt`、`adjudicate_hint`）
- Test: `tests/test_fusion.py`（追加 `JudgeCallTest`、`HintTest`，用 monkeypatch 替掉 `chat`）

**Step 1: 写失败测试**

```python
from unittest.mock import patch  # noqa: E402


class JudgeCallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.cands = [{"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛"},
                     {"name": "大黄甘草汤", "function": "胃肠积热，大便秘结"}]
        cls.top = FakeTop()

    def test_prompt_contains_evidence_and_candidates(self) -> None:
        captured = {}

        def fake_chat(messages, cfg=None):
            captured["msgs"] = messages
            return '{"reasoning":{"verdict":"valid"},"formulas":[]}'

        with patch("agent.fusion.chat", fake_chat):
            judge("胃隐隐地疼，一吃凉的就加重", ["遇冷加重"], self.top,
                  self.cands, self.kb, LLMConfig(model="m", temperature=0.0))
        user = captured["msgs"][1]["content"]
        self.assertIn("遇冷加重", user)
        self.assertIn("理中汤", user)
        self.assertIn("脾胃虚寒，呕吐腹痛", user)

    def test_llm_error_returns_none(self) -> None:
        def boom(messages, cfg=None):
            raise LLMError("403")

        with patch("agent.fusion.chat", boom):
            out = judge("x", [], self.top, self.cands, self.kb, LLMConfig(model="m"))
        self.assertIsNone(out)

    def test_broken_json_returns_none(self) -> None:
        with patch("agent.fusion.chat", lambda m, cfg=None: "不是 JSON"):
            self.assertIsNone(
                judge("x", [], self.top, self.cands, self.kb, LLMConfig(model="m")))


class HintTest(unittest.TestCase):
    """提名必须由现有 atoms 重跑 diagnose 裁定，不采信 LLM 的自我陈述。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_supported_hint_gets_tier(self) -> None:
        hits = [SymptomHit(atom_id=a, name=self.kb.atom(a)["name"], source="text",
                           confidence=1.0, match="exact")
                for a in _atoms_of("S-07", self.kb, 4)]
        v = FormulaVerdict(name="理中汤", relevance="match", syndrome_hint="S-07")
        out = adjudicate_hint(v, hits, self.kb)
        self.assertIn(out.syndrome_hint_tier, ("confirmed", "suspected"))

    def test_unsupported_hint_is_cleared(self) -> None:
        v = FormulaVerdict(name="理中汤", relevance="match", syndrome_hint="S-07")
        out = adjudicate_hint(v, [], self.kb)
        self.assertEqual(out.syndrome_hint, "")


def _atoms_of(syndrome_id: str, kb, n: int = 4) -> list[str]:
    """取该证型的前 n 个主症原子，用于构造"够格"的 hits。"""
    syn = next(s for s in kb.syndromes["syndromes"] if s["id"] == syndrome_id)
    out: list[str] = []
    for item in syn["primary"]:
        for alt in item.get("alternatives") or []:
            if "atom" in alt:
                out.append(alt["atom"])
            elif "group" in alt:
                out.extend(kb.groups[alt["group"]]["atoms"])
        if len(out) >= n:
            break
    return out[:n]
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: FAIL — `ImportError: cannot import name 'judge'`

**Step 3: 实现**

追加到 `agent/fusion.py`：

```python
_JUDGE_SYSTEM = """你是中医脾胃病门诊的复核医师。给你一段患者原话、系统识别到的症状、
系统给出的证型及其判据明细，以及若干首从典籍中检索到的候选方。你要做两件事。

一、复核推理链。判断"这些症状能否支撑这个证型"：
   - valid：识别到的症状足以支撑，且没有相互矛盾的证据
   - weak：方向大致对，但关键判据不全，或有一条证据把握不大
   - invalid：证据与结论冲突（例如判为虚寒，却只有热象）
   同时指出 weakest：已识别症状里"若它不成立、结论就会翻转"的那一条。
   只能从给出的症状里选，不要编造。

二、判断每首候选方与本证型的方向：
   - match：方向一致（如虚寒证 → 温中散寒类）
   - opposite：方向相反（寒热相反、虚实相反、升降相反、补泻相反）
   - unrelated：方向不冲突，但主治别的病（如治咽喉肿痛）
   必须给 basis：要么引用本证型治法里的一个动作词（如「温中散寒」），
   要么引用该方功效段里的原文片段。两者都不占就不要给这条。
   若某首方让你怀疑"真正的证型可能不是给出的这个"，可在 hint 里填
   23 个证型的编号（形如 S-07），没有就留空。

只输出 JSON，不要解释、不要代码块围栏：
{"reasoning":{"verdict":"valid|weak|invalid","weakest":"...","note":"不超过30字"},
 "formulas":[{"i":1,"relevance":"match","basis":"温中散寒","hint":""}]}"""


def _judge_prompt(text: str, hits, top, candidates: list[dict], kb: Knowledge) -> str:
    names = "、".join(f"{h}（{getattr(h, 'match', 'exact')}）" if not isinstance(h, str)
                      else h for h in hits) or "（无）"
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    lines = [f"患者原话：{text}",
             f"已识别症状：{names}",
             f"当前证型：{getattr(top, 'name', '')}（{getattr(top, 'tier', '')}）"]
    if syn:
        for kind, label in (("primary", "主症"), ("secondary", "次症"),
                            ("tongue", "舌象"), ("pulse", "脉象")):
            items = syn.get(kind) or []
            if not items:
                continue
            marks = []
            for i, item in enumerate(items, 1):
                mark = "✓" if _satisfied(getattr(top, "evidence", []), item) else "✗"
                marks.append(f"{mark}{item['text']}")
            lines.append(f"  {label}：" + " ".join(marks))
        lines.append(f"治法：{syn['treatment_principle']}")
    else:
        lines.append(f"治法：{getattr(top, 'note', '')}")
    lines.append("")
    lines.append(f"候选方（{len(candidates)} 首）：")
    for i, c in enumerate(candidates, 1):
        lines.append(f"[{i}] {c['name']} | {c.get('function', '')}")
    return "\n".join(lines)


def _satisfied(evidence, item: dict) -> bool:
    for ev in evidence:
        if (ev.text or "").strip() == (item.get("text") or "").strip():
            return bool(ev.satisfied)
    return False


def judge(text: str, hits, top, candidates: list[dict], kb: Knowledge,
          cfg: LLMConfig | None = None) -> FusionOutcome | None:
    """一次判定调用。无 key / 超时 / 格式坏一律返回 None，不抛。"""
    if not text or not candidates:
        return None
    cfg = cfg or LLMConfig(temperature=0.0)
    if not cfg.available():
        return None
    msgs = [{"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _judge_prompt(text, hits, top, candidates, kb)}]
    try:
        raw = chat(msgs, cfg)
    except (LLMError, OSError, TimeoutError):
        return None
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    atom_names = {getattr(h, "name", h) for h in hits}
    return validate_judge(data, candidates, top, kb, atom_names)


def adjudicate_hint(v: FormulaVerdict, hits, kb: Knowledge) -> FormulaVerdict:
    """提名裁定：用**现有 atoms** 重跑 diagnose，LLM 自己说的话不算数。

    达 suspected/confirmed 才保留，否则清空——宁可漏一个真方向，
    也不凭空多一个假结论。
    """
    if not v.syndrome_hint or not hits:
        return FormulaVerdict(v.name, v.relevance, v.basis, "", "")
    from .diagnose import diagnose  # noqa: PLC0415  避免循环导入

    tier = ""
    for c in diagnose(hits, kb):
        if c.syndrome_id == v.syndrome_hint:
            tier = c.tier
            break
    if tier in ("confirmed", "suspected"):
        return FormulaVerdict(v.name, v.relevance, v.basis, v.syndrome_hint, tier)
    return FormulaVerdict(v.name, v.relevance, v.basis, "", "")
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: PASS（18 项）

**Step 5: 提交**

```bash
git add agent/fusion.py tests/test_fusion.py
git commit -m "feat(fusion): 判定调用 + 提名由 diagnose 裁定（LLM 只指认不判定）"
```

---

## Task 7: 健康建议生成与校验

**Files:**
- Modify: `agent/fusion.py`（追加 `advise`、`_advise_prompt`、`validate_advice`）
- Test: `tests/test_fusion.py`（追加 `AdviseTest`）

**Step 1: 写失败测试**

```python
from agent.fusion import validate_advice  # noqa: E402


class AdviseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.top = FakeTop()

    def test_keeps_advice_with_valid_basis(self) -> None:
        raw = [{"text": "少吃生冷，水果放常温再吃", "basis": "温中散寒"},
               {"text": "注意腹部保暖，睡觉盖好肚子", "basis": "温中散寒"},
               {"text": "三餐定时，别饿一顿饱一顿", "basis": "健脾益气"}]
        out = validate_advice(raw, self.top, self.kb)
        self.assertEqual(len(out), 3)

    def test_drops_advice_with_foreign_basis(self) -> None:
        raw = [{"text": "多吃点绿豆汤解暑", "basis": "清热化湿"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])

    def test_drops_advice_containing_herb_names(self) -> None:
        raw = [{"text": "可以泡点黄芪水喝", "basis": "温中散寒"},
               {"text": "注意腹部保暖", "basis": "温中散寒"},
               {"text": "三餐定时", "basis": "温中散寒"}]
        out = validate_advice(raw, self.top, self.kb)
        self.assertNotIn("黄芪", " ".join(a.text for a in out))

    def test_below_three_falls_back(self) -> None:
        raw = [{"text": "注意腹部保暖", "basis": "温中散寒"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])

    def test_rejects_overlong_and_short(self) -> None:
        raw = [{"text": "短", "basis": "温中散寒"},
               {"text": "长" * 100, "basis": "温中散寒"},
               {"text": "三餐定时", "basis": "温中散寒"}]
        self.assertEqual(validate_advice(raw, self.top, self.kb), [])
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: FAIL — `ImportError: cannot import name 'validate_advice'`

**Step 3: 实现**

追加到 `agent/fusion.py`：

```python
_ADVISE_SYSTEM = """你是中医脾胃病门诊的健康宣教员。根据给出的证型与治法，写 3–5 条
饮食起居建议。硬性要求：

1. 每条必须标注 basis：从「治法」里挑一个词原样填写，表示这条建议服务于哪个治法。
2. 只谈饮食、起居、作息、情绪、运动，**不得出现任何中药名、中成药名、剂量**。
3. 每条 10–60 字，具体可执行，不要写"注意饮食"这类空话。
4. 不要说"可以治愈""一定有效"，不要提证型名以外的诊断术语。
5. 不要出现与治法方向相反的建议（如治法为温中散寒时，不要建议清热、吃寒凉之物）。

只输出 JSON 数组，不要解释、不要代码块围栏：
[{"text":"少吃生冷，水果放常温再吃","basis":"温中散寒"}]"""

ADVICE_MIN, ADVICE_MAX = 3, 5
ADVICE_LEN = (10, 60)


def validate_advice(raw, top, kb: Knowledge) -> list:
    """三道校验：basis 必须是治法动作词 / 不含药名 / 条数与长度。

    药名检查会连带拦掉「生姜、大枣、山药」这类药食同源词——有意为之，
    不为它们开白名单，否则白名单本身会变成新的知识散落处。
    """
    from .models import HealthAdvice  # noqa: PLC0415

    if not isinstance(raw, list):
        return []
    actions = _treatment_actions(top, kb)
    herbs = list(kb.herb_index.keys())
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "") or "").strip()
        basis = str(item.get("basis", "") or "").strip()
        if not (ADVICE_LEN[0] <= len(text) <= ADVICE_LEN[1]):
            continue
        if not any(a in basis for a in actions):
            continue
        if any(h in text for h in herbs):
            continue
        out.append(HealthAdvice(text=text, basis=basis))
        if len(out) >= ADVICE_MAX:
            break
    return out if len(out) >= ADVICE_MIN else []


def advise(top, hits, kb: Knowledge, cfg: LLMConfig | None = None) -> list:
    """生成健康建议。任何失败返回空列表，调用方回退到模板条款。"""
    cfg = cfg or LLMConfig(temperature=0.4)
    if not cfg.available() or top is None:
        return []
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not syn:
        return []
    symptoms = "、".join(getattr(h, "name", str(h)) for h in hits[:6]) or "（未记录）"
    user = (f"证型：{syn['name']}\n治法：{syn['treatment_principle']}\n"
            f"主要症状：{symptoms}\n\n只输出 JSON 数组。")
    try:
        raw = chat([{"role": "system", "content": _ADVISE_SYSTEM},
                    {"role": "user", "content": user}], cfg)
    except (LLMError, OSError, TimeoutError):
        return []
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, TypeError):
        return []
    return validate_advice(data, top, kb)
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_fusion -v`
Expected: PASS（23 项）

**Step 5: 提交**

```bash
git add agent/fusion.py tests/test_fusion.py
git commit -m "feat(fusion): 健康建议生成与三道校验（治法锚定、不含药名）"
```

---

## Task 8: 接入 pipeline

**Files:**
- Modify: `agent/pipeline.py`（`run` 新增 `fusion: bool = False`；步骤 5 之后插入 6–8）

**Step 1: 写失败测试**

`tests/test_pipeline_fusion.py`：

```python
"""融合步骤的编排契约：开关、降级、只增不删。全部用桩替掉 LLM。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from agent.models import (DiagnosisResult, FormulaVerdict, FusionOutcome,
                          ReasoningAudit)
from agent.pipeline import run
from agent.store import load_knowledge

TEXT = "胃隐隐地疼，捂着热乎乎的能好些，一吃凉的就加重，手脚总是凉，还老吐清水"


class FusionOffTest(unittest.TestCase):
    def test_default_off_keeps_old_shape(self) -> None:
        kb = load_knowledge()
        res = run(text=TEXT, kb=kb)
        self.assertEqual(res.semantic_formulas, [])
        self.assertEqual(res.fusion_status, "")
        self.assertIsNone(res.audit)


class FusionOnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_invalid_downgrades_to_followup(self) -> None:
        """C 档：verdict=invalid → 不出方、转追问、语义方全不输出。"""
        bad = FusionOutcome(audit=ReasoningAudit(verdict="invalid", weakest="遇冷加重"),
                            verdicts=[])
        with patch("agent.pipeline.judge", lambda *a, **k: bad):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertTrue(res.insufficient)
        self.assertTrue(res.followup)
        self.assertEqual(res.recommendations, [])
        self.assertEqual(res.semantic_formulas, [])

    def test_judge_failure_is_conservative(self) -> None:
        """判定失败：不加任何语义方，但原有方剂保持不变。"""
        base = run(text=TEXT, kb=self.kb)
        rows = [{"name": "理中汤", "function": "脾胃虚寒", "source": "《伤寒论》",
                 "composition": ["人参", "干姜", "白术", "甘草"], "usage": "水煎服"}]
        with patch("agent.pipeline.recall", lambda *a, **k: (rows, "ok:1")),              patch("agent.pipeline.judge", lambda *a, **k: None):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.recommendations],
                         [r.formula.name for r in base.recommendations])
        self.assertEqual(res.semantic_formulas, [])

    def test_only_match_formulas_are_added(self) -> None:
        """判定为 unrelated/opposite 的候选不进结果。"""
        def fake_judge(text, hits, top, cands, kb, cfg=None):
            vs = [FormulaVerdict(name=c["name"], relevance="unrelated") for c in cands]
            vs[0] = FormulaVerdict(name=cands[0]["name"], relevance="match",
                                   basis="温中散寒")
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=vs)

        with patch("agent.pipeline.judge", fake_judge), \
             patch("agent.pipeline.recall", lambda *a, **k: (
                 [{"name": "理中汤", "function": "脾胃虚寒，呕吐腹痛",
                   "source": "《伤寒论》", "composition": ["人参", "干姜", "白术", "甘草"],
                   "usage": "水煎服"}], "ok:1")):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        names = [r.formula.name for r in res.semantic_formulas]
        self.assertEqual(names, ["理中汤"])

    def test_existing_mapped_candidates_never_removed(self) -> None:
        """只增不删：即使判定把所有候选都判 unrelated，映射路径的方一首不少。"""
        base = [r.formula.name for r in run(text=TEXT, kb=self.kb).recommendations]

        def fake_judge(text, hits, top, cands, kb, cfg=None):
            vs = [FormulaVerdict(name=c["name"], relevance="unrelated") for c in cands]
            return FusionOutcome(audit=ReasoningAudit(verdict="valid"), verdicts=vs)

        with patch("agent.pipeline.judge", fake_judge):
            res = run(text=TEXT, kb=self.kb, fusion=True)
        self.assertEqual([r.formula.name for r in res.recommendations], base)
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_pipeline_fusion -v`
Expected: FAIL — `TypeError: run() got an unexpected keyword argument 'fusion'`

**Step 3: 实现**

`agent/pipeline.py` 顶部导入区追加：

```python
from .ancient_semantic import recall
from .fusion import advise, adjudicate_hint, judge
```

`run` 签名在 `backend: str = "json",` 之后追加：

```python
    fusion: bool = False,
    fusion_mode: str = "downgrade",
```

（`fusion_mode` 只接受 `"downgrade"`（C 档，默认）与 `"veto"`（B 档预留），
本任务只实现 `downgrade`，`veto` 抛 `ValueError` —— 留位不实现。）

在“6. 生成”那一行**之前**插入：

```python
    # 6. 语义召回 + 判定仲裁（规格 §5）。全在闸门之后：证据不足已在上方返回。
    if fusion:
        _run_fusion(result, text or "", hits, top, active, profile, kb, llm_cfg,
                    fusion_mode)
```

并在 `run` 之外新增：

```python
def _run_fusion(result: DiagnosisResult, text: str, hits, top, active: set[str],
                profile, kb: Knowledge, llm_cfg, mode: str) -> None:
    """步骤 6–8：语义召回 → 判定 → 建议。

    三条不变量：
      1 只增不删 —— 语义方单独存放，绝不从 `result.recommendations` 里移除任何项
      2 只能降级 —— verdict=invalid 转追问，但不能换证型
      3 新方同样过 check_formula
    """
    if mode != "downgrade":
        raise ValueError(f"未实现的 fusion_mode: {mode}")

    # 6.1 召回
    rows, status = recall(text, hits, top, kb)
    result.fusion_status = status
    if not rows:
        result.trace.append(f"语义召回：{status}")
        return
    result.trace.append(f"语义召回：{len(rows)} 首候选（{status}）")

    # 6.2 判定
    outcome = judge(text, hits, top, rows, kb, llm_cfg)
    if outcome is None:
        result.trace.append("判定未生效：不加语义方，推理按原结论走")
        return
    result.audit = outcome.audit
    result.fusion_status = f"{status}/judged"

    if outcome.audit.verdict == "invalid":
        result.insufficient = True
        result.followup = _followup(
            [c for c in result.candidates if c.tier != "excluded"], kb)
        result.recommendations = []
        result.trace.append(
            f"判定为 invalid（最不可靠证据：{outcome.audit.weakest or '未指明'}），"
            f"按降级档不出方，转追问"
        )
        return
    if outcome.audit.verdict == "weak":
        result.trace.append(f"判定为 weak（最不可靠证据：{outcome.audit.weakest or '未指明'}）")

    # 6.3 只把 match 且通过安全校验的方加成佐证
    by_name = {r["name"]: r for r in rows}
    for v in outcome.verdicts:
        if v.syndrome_hint:
            result.verdicts.append(adjudicate_hint(v, hits, kb))
        else:
            result.verdicts.append(v)
        if v.relevance != "match":
            continue
        row = by_name.get(v.name)
        if not row:
            continue
        cand = FormulaCandidate(
            name=row["name"], source_kind="ancient",
            composition=list(row.get("composition") or []),
            local_source=row.get("source", ""), local_usage=row.get("usage", ""),
            dosage=row.get("usage", ""), score=float(row.get("sem", 0.0)),
            rank_reason=[f"语义召回 {row.get('sem', 0):.2f}", f"依据 {v.basis}"],
            syndrome_id=top.syndrome_id, syndrome_name=top.name,
        )
        if any(r.formula.name == cand.name for r in result.recommendations):
            continue
        report = check_formula(cand, kb, profile=profile, active_atoms=active,
                               syndrome_id=top.syndrome_id,
                               syndrome_name=top.name, raw_text=text)
        if report.action == "block":
            continue      # 新路径不能成为绕过安全层的后门
        rec = FormulaRecommendation(formula=cand, safety=report, is_backup=True)
        result.semantic_formulas.append(rec)

    if result.semantic_formulas:
        result.trace.append(
            f"语义方落地 {len(result.semantic_formulas)} 首："
            f"{'、'.join(r.formula.name for r in result.semantic_formulas)}"
        )
    else:
        result.trace.append("语义方：判定后无可用候选")

    # 6.4 建议生成（失败回退模板，不影响出方）
    advice = advise(top, hits, kb, llm_cfg)
    if advice:
        result.health_advice = advice
        result.trace.append(f"健康建议：LLM 生成 {len(advice)} 条（已过治法校验）")
    else:
        result.trace.append("健康建议：生成失败或校验不足，回退模板条款")
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_pipeline_fusion -v`
Expected: PASS（5 项）

**Step 5: 全量回归（fusion 默认关闭，行为必须逐字不变）**

Run: `uv run python -m unittest discover -s tests -t . 2>&1 | grep -E "^Ran|^OK|^FAILED"`
Expected: `OK`，用例数 = 原 169 + 新增

Run: `uv run python eval/run_eval.py 2>&1 | grep -E "完整链路"`
Expected: 仍 `51/51`

**Step 6: 提交**

```bash
git add agent/pipeline.py tests/test_pipeline_fusion.py
git commit -m "feat(pipeline): 接入语义召回与判定仲裁（默认关闭，只增不删）"
```

---

## Task 9: 输出层呈现

**Files:**
- Modify: `agent/compose.py`（患者端警告；医生端【语义佐证】【兼见方向】；健康建议替换模板）
- Modify: `main.py`（`--fusion` 开关；JSON 字段）
- Test: `tests/test_compose_fusion.py`

**Step 1: 写失败测试**

`tests/test_compose_fusion.py`：

```python
from __future__ import annotations

import unittest

from agent.compose import compose
from agent.models import (DiagnosisResult, FormulaCandidate, FormulaRecommendation,
                          HealthAdvice, SafetyReport, SyndromeCandidate)
from agent.store import load_knowledge

KB = load_knowledge()


def _result() -> DiagnosisResult:
    r = DiagnosisResult()
    r.candidates = [SyndromeCandidate(syndrome_id="S-07", name="脾胃虚寒证",
                                      tier="confirmed", score=0.6, m=2, s=2, t_ratio=0.0)]
    f = FormulaCandidate(name="理中汤", source_kind="guideline")
    r.recommendations = [FormulaRecommendation(formula=f, safety=SafetyReport(action="ok"))]
    return r


class PatientAdviceTest(unittest.TestCase):
    def test_uses_health_advice_when_present(self) -> None:
        r = _result()
        r.health_advice = [HealthAdvice(text="少吃生冷，水果放常温", basis="温中散寒"),
                           HealthAdvice(text="注意腹部保暖", basis="温中散寒"),
                           HealthAdvice(text="三餐定时", basis="健脾益气")]
        text = compose(r, KB).patient_text
        self.assertIn("少吃生冷", text)
        self.assertNotIn("慎起居", text)

    def test_falls_back_to_template(self) -> None:
        text = compose(_result(), KB).patient_text
        self.assertIn("慎起居", text)

    def test_patient_never_sees_formula_names(self) -> None:
        """既有安全不变量：患者端不出现方名（含语义方）。"""
        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="干姜粥", source_kind="ancient"),
            safety=SafetyReport(action="ok"), is_backup=True)]
        text = compose(r, KB).patient_text
        self.assertNotIn("干姜粥", text)
        self.assertIn("典籍", text)  # 只给"有方向不符的记载已排除"这类说明或计数

    def test_disclaimer_always_present(self) -> None:
        self.assertIn("不能替代", compose(_result(), KB).patient_text)


class ClinicianSemanticTest(unittest.TestCase):
    def test_lists_semantic_formulas_with_basis(self) -> None:
        r = _result()
        r.semantic_formulas = [FormulaRecommendation(
            formula=FormulaCandidate(name="干姜粥", source_kind="ancient",
                                     local_source="《寿亲养老新书》", rank_reason=["依据 温中散寒"]),
            safety=SafetyReport(action="ok"), is_backup=True)]
        text = compose(r, KB).clinician_text
        self.assertIn("干姜粥", text)
        self.assertIn("温中散寒", text)
```

**Step 2: 运行，确认失败**

Run: `uv run python -m unittest tests.test_compose_fusion -v`
Expected: FAIL — 断言失败（患者端未使用 health_advice）

**Step 3: 实现**

`agent/compose.py` `patient_tail` 里把【生活调理】段改为：

```python
    lines: list[str] = []
    if not result.halted:
        advice = result.health_advice
        lines += ["", "【生活调理】"]
        if advice:
            for i, item in enumerate(advice, 1):
                lines.append(f"{i}. {item.text}")
        else:
            for i, item in enumerate(kb.syndromes.get("lifestyle", []), 1):
                lines.append(f"{i}. {item['text']}")
```

`patient_intro` 在 `【调理方向】` 段**之前**插入（只在有专属建议或语义方时出现）：

```python
    if result.semantic_formulas:
        # 患者端不列方名：方名是可执行信息，一旦出现就可能被自行抓药。
        lines.append("")
        lines.append("【典籍参考】")
        lines.append(
            f"另检索了典籍方 {len(result.semantic_formulas)} 首与你的描述方向相近，"
            "已作为参考交予医师；其中方向相反的记载已排除，不作为你的参考。"
        )
```

`clinician_body` 在【推荐方剂】段**之后**追加：

```python
    if result.semantic_formulas:
        lines.append("")
        lines.append("【语义佐证（未纳入证型映射）】")
        for rec in result.semantic_formulas:
            f = rec.formula
            basis = next((x.replace("依据 ", "") for x in f.rank_reason
                          if x.startswith("依据 ")), "")
            lines.append(f"  · {f.name}｜{f.local_source or '未标注'}｜依据 {basis or '—'}")
        lines.append("  注：本块来自患者描述→功效段语义召回，未经证型映射验证。")

    opposite = [v for v in result.verdicts if v.relevance == "opposite"]
    if opposite:
        lines.append("")
        lines.append("【方向相反（已排除）】")
        for v in opposite[:5]:
            lines.append(f"  · {v.name}｜依据 {v.basis or '—'}")

    hinted = [v for v in result.verdicts if v.syndrome_hint and v.syndrome_hint_tier]
    if hinted:
        lines.append("")
        lines.append("【另一可能方向（供参考，未纳入首推）】")
        for v in hinted[:3]:
            name = next((c.name for c in result.candidates
                         if c.syndrome_id == v.syndrome_hint), v.syndrome_hint)
            lines.append(f"  · {name}（{v.syndrome_hint_tier}）← 由《{v.name}》的方向推得，"
                         f"判据已复核")
```

`main.py` 加开关：

```python
    ap.add_argument("--fusion", action="store_true",
                    help="启用典籍语义召回 + 融合仲裁（需 DASHSCOPE_API_KEY）")
```

`run(...)` 调用处追加 `fusion=args.fusion,`。

JSON payload 追加：

```python
            "semantic_formulas": [
                {"name": r.formula.name, "source": r.formula.local_source,
                 "basis": next((x.replace("依据 ", "") for x in r.formula.rank_reason
                                if x.startswith("依据 ")), ""),
                 "action": r.safety.action}
                for r in result.semantic_formulas
            ],
            "audit": ({"verdict": result.audit.verdict,
                       "weakest": result.audit.weakest,
                       "note": result.audit.note} if result.audit else None),
            "verdicts": [
                {"name": v.name, "relevance": v.relevance, "basis": v.basis,
                 "hint": v.syndrome_hint, "hint_tier": v.syndrome_hint_tier}
                for v in result.verdicts
            ],
            "health_advice": [
                {"text": a.text, "basis": a.basis} for a in result.health_advice
            ],
            "fusion_status": result.fusion_status,
```

**Step 4: 运行，确认通过**

Run: `uv run python -m unittest tests.test_compose_fusion -v`
Expected: PASS（5 项）

Run: `uv run python -m unittest discover -s tests -t . 2>&1 | grep -E "^Ran|^OK|^FAILED"`
Expected: `OK`

**Step 5: 手动看一次真实输出（需额度）**

Run:
```bash
cd /d/workspace/src/tcm && HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe main.py \
  "胃隐隐地疼，捂着热乎乎的能好些，一吃凉的就加重，手脚总是凉，还老吐清水" \
  --llm-atoms --fusion --trace 2>&1 | head -40
```
Expected: `【生活调理】` 下是 3–5 条与虚寒相关的具体建议（不是「慎起居…」），
且患者端不出现任何方名

**Step 6: 提交**

```bash
git add agent/compose.py main.py tests/test_compose_fusion.py
git commit -m "feat(compose): 语义佐证与方向相反分块，健康建议替换模板条款"
```

---

## Task 10: 评估脚本（四个实验）

**Files:**
- Create: `eval/fusion_eval.py`

**Step 1: 实现 ①-召回（零成本，先跑这个）**

```python
"""融合仲裁的四个实验（规格 §11）。

    python eval/fusion_eval.py recall        # ① 留一边：新路径能否找回映射漏掉的方（无需 LLM）
    python eval/fusion_eval.py opposite      # ② 负向注入：会不会引狼入室
    python eval/fusion_eval.py injection     # ③ 错误注入：推理校验是否真在读证据
    python eval/fusion_eval.py regress       # ④ 回归：55 例 + A/B/C/D
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.ancient_semantic import recall            # noqa: E402
from agent.diagnose import diagnose                  # noqa: E402
from agent.llm import LLMConfig                      # noqa: E402
from agent.normalize import normalize                # noqa: E402
from agent.store import load_knowledge               # noqa: E402

CASES = ROOT / "eval" / "e2e" / "cases_a.jsonl"


def _load(split: str) -> list[dict]:
    rows = [json.loads(x) for x in CASES.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows


def exp_recall(kb, n_per_syndrome: int = 10) -> None:
    """① 留一边：把强映射方从"应该能召回"的名单里扣掉，只看语义路能不能捞回。

    口径分开报：
      召回率 = 被扣掉的方里有多少进了 top_n（检索层上限，不花额度）
      采纳率 = 进 top_n 的又被判定为 match 的比例（另跑，需要 LLM）
    """
    index = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))
    hidden: dict[str, set[str]] = {}
    rng = random.Random(20261115)
    for sid, entry in index["syndromes"].items():
        names = [c["name"] for c in entry["candidates"]]
        hidden[sid] = set(rng.sample(names, min(n_per_syndrome, len(names))))

    hit = tot = 0
    per_syndrome: dict[str, list[int]] = {}
    for r in _load("a"):
        sid = r["expected"]["syndrome"]
        if sid not in hidden:
            continue
        text = r["text"]
        hits = normalize(text=text, kb=kb)
        top = diagnose(hits, kb)[0]
        rows, _ = recall(text, hits, top, kb)
        # recall 已排除不了"被扣掉的方"，因为它不查映射索引——这里只需比对名单
        names = {x["name"] for x in rows}
        want = hidden[sid]
        got = len(want & names)
        hit += got
        tot += len(want)
        per_syndrome.setdefault(sid, [0, 0])
        per_syndrome[sid][0] += got
        per_syndrome[sid][1] += len(want)
    print(f"① 留一边召回：{hit}/{tot} = {hit / tot:.3f}")
    for sid, (a, b) in sorted(per_syndrome.items(), key=lambda kv: kv[1][0] / kv[1][1]):
        print(f"   {sid} {a}/{b} = {a / b:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["recall", "opposite", "injection", "regress"])
    args = ap.parse_args()
    kb = load_knowledge()
    if args.which == "recall":
        exp_recall(kb)


if __name__ == "__main__":
    main()
```

**Step 2: 跑 ①**

Run: `HF_HUB_OFFLINE=1 /d/workspace/env/miniconda3/envs/py310/python.exe eval/fusion_eval.py recall`
Expected: 打印总召回率与按证型明细。

**判据（与随机基线比较，不拍一个凭空的绝对值）：** 每证型隐藏 10 首、候选池 14,835、
取 top30，随机期望命中 `10 × 30 / 14835 ≈ 0.02` 首，即召回率基线约 0.002。
- 召回率 ≥0.10（约 1 首/证型）→ 检索层明确有效，继续做判定层
- 0.02–0.10 → 有效但偏弱，先调 `K_SEM` / 扩写串再判
- 接近 0.002 → 检索层不成立，不要烧额度做判定

**Step 3: 实现 ②③④ 并逐个跑**

②（`opposite`）：对 20 条样本，各掺 2 首该证型 `exclude`/反向证型的 anchors 方，跑
`judge`，统计 `opposite` 拦截率与 `match` 误拦率。
③（`injection`）：把样本的 `遇冷加重` 替换为 `遇热加重` 后重跑 `judge`，统计
`weakest` 是否指向被替换的原子。
④（`regress`）：依次调 `eval/run_eval.py`、`eval/atom_eval.py`、`eval/e2e/run.py`、
`eval/e2e/dialog.py`，比对记录值。

具体代码按上述结构扩展，每个实验输出两行：原始数值 + 与记录值的差。

**Step 4: 提交**

```bash
git add eval/fusion_eval.py
git commit -m "feat(eval): 融合仲裁四实验（留一边/负向注入/错误注入/回归）"
```

---

## Task 11: 文档与收尾

**Files:**
- Modify: `README.md`、`eval/COLLOQUIAL_CHANGELOG.md`
- Create: `docs/superpowers/specs/` 内补一节「实施结果」

**Step 1: README 补两条命令**

```bash
uv run python main.py "..." --llm-atoms --fusion   # 语义召回 + 融合仲裁
D:/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_func_index.py  # 离线建向量
```

**Step 2: 规格补「§15 实施结果」**

写实测值：召回率、采纳率、拦截率、误拦率、`weakest` 命中率、四组回归、token 与延迟。
**低于预期的项如实写**，包括没做成的部分。

**Step 3: 跑全量回归并提交**

```bash
cd /d/workspace/src/tcm
uv run python -m unittest discover -s tests -t . 2>&1 | grep -E "^Ran|^OK|^FAILED"
uv run python eval/run_eval.py 2>&1 | grep -E "完整链路"
git add -A
git commit -m "docs: 融合仲裁实施结果与已知边界"
```

---

## 验收清单

| # | 项 | 判据 |
|---|---|---|
| 1 | fusion 关闭时行为不变 | 55 例 51/51；A/B/C/D 四组数值逐位一致 |
| 2 | 只增不删 | `test_existing_mapped_candidates_never_removed` 通过 |
| 3 | 只能降级 | `test_invalid_downgrades_to_followup` 通过 |
| 4 | 新方过安全校验 | `block` 的方不出现在 `semantic_formulas` |
| 5 | 患者端不出现方名 | `test_patient_never_sees_formula_names` 通过 |
| 6 | 建议可校验 | 每条 `basis` 是治法动作词；无药名 |
| 7 | 检索层立得住 | ① 召回率 ≥0.30 |
| 8 | 不引狼入室 | ② 反向拦截率高、正常误拦率低 |
| 9 | 推理校验有判别力 | ③ `weakest` 指向注入项的比例显著高于随机 |
