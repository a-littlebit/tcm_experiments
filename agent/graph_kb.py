"""图谱后端适配器（原型验证阶段）。

driver 延迟导入：backend="json" 时不会加载 neo4j 包，默认路径保持零第三方依赖。
凭据只从环境变量读取，不写入任何文件。设计见 docs/superpowers/specs/2026-11-14-neo4j-migration-design.md。
"""

from __future__ import annotations

import os
from pathlib import Path

from agent.store import Knowledge

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URI = "bolt://localhost:7687"


_DRIVER = None


def _driver():
    """进程内复用 driver（每次新建握手约 2 秒，在线检索不可接受）。

    即使命中缓存也先校验密码：缺凭据时必须明确报错，不能被单例绕过。
    """
    global _DRIVER
    from neo4j import GraphDatabase

    pwd = os.environ.get("NEO4J_PASSWORD")
    if not pwd:
        raise RuntimeError(
            "未设置 NEO4J_PASSWORD：图谱后端需要凭据，且凭据不得写入文件"
        )
    if _DRIVER is None:
        uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
        _DRIVER = GraphDatabase.driver(uri, auth=("neo4j", pwd))
    return _DRIVER


def cypher(query: str, **params) -> list[dict]:
    """执行单条 Cypher，返回 dict 列表。连接失败时原样抛出，不静默降级。"""
    with _driver().session() as s:
        return [r.data() for r in s.run(query, **params)]


def _load_meta() -> dict:
    """一次性取回四个原始 dict；它们是父类算法逐字复用所必需的完整结构。

    真正的大头（13,516 条 name_resolution 与 8.9 MB 语料）不在这里：
    前者走 resolve_herb 的按需 Cypher，后者走 MATCHES 关系。
    """
    rows = cypher("MATCH (m:TCM_Meta) RETURN m.key AS key, m.payload AS payload")
    import json
    return {r["key"]: json.loads(r["payload"]) for r in rows}


class GraphKnowledge(Knowledge):
    """与 Knowledge 同接口的图谱后端。

    继承父类以复用 normalize / diagnose / safety / rewrite / term_index /
    herb_index / groups 的全部算法；仅把 13,516 条药名归一表换成按需 Cypher。
    """

    def __init__(self):
        meta = _load_meta()
        missing = {"l1", "syndromes", "safety", "herbs"} - set(meta)
        if missing:
            raise RuntimeError(f"图谱 Meta 缺少 {sorted(missing)}，请先导入快照")
        super().__init__(
            l1=meta["l1"],
            syndromes=meta["syndromes"],
            herbs=meta["herbs"],
            safety=meta["safety"],
        )
        self._cypher = cypher
        self._graph_backend = True
        self._alias_map: dict[str, str] | None = None

    def _ensure_alias_map(self) -> dict[str, str]:
        """一次 Cypher 批量取回别名 -> 规范名，惰性缓存。

        早期实现逐个药名发 Cypher，单次 run() 达 158 次往返（N+1）。
        这里改为一条查询构建映射，之后全部本地查；映射约 300 KB 量级，
        仍远小于 JSON 路线的 8.9 MB 语料 + 875 KB 原始别名表。
        ORDER BY 保证与原先「按规范名排序取首个」的优先级一致。
        """
        if self._alias_map is None:
            rows = cypher(
                "MATCH (h:TCM_Herb) RETURN h.name AS name, h.aliases AS aliases "
                "ORDER BY h.name")
            m: dict[str, str] = {}
            for r in rows:
                for a in (r["aliases"] or []):
                    m.setdefault(a, r["name"])
            self._alias_map = m
        return self._alias_map

    def resolve_herb(self, name: str):
        hit = self.herb_index.get(name)
        if hit:
            return hit
        canon = self._ensure_alias_map().get(name)
        return self.herb_index.get(canon) if canon else None

    def canonical_herb(self, name: str):
        rec = self.resolve_herb(name)
        return rec["name"] if rec else None


class GraphCorpus:
    """与 Corpus 同名接口的占位实现。

    图谱后端不走 BM25 全量倒排：古籍佐证直接查 MATCHES 关系，
    因此 docs / doc_texts / avg_len / search / idf 都不可用，且必须明确报错，
    不能静默降级成旧结果。
    """

    def __init__(self):
        self.available = True

    @property
    def docs(self):
        raise RuntimeError("图谱后端不加载全量语料，请走 MATCHES 关系检索")

    doc_texts = docs
    avg_len = docs

    def doc(self, idx):
        raise RuntimeError("图谱后端不按 doc_idx 索引，请走 MATCHES 关系检索")

    def search(self, terms, top_k=20):
        raise NotImplementedError(
            "BM25 回退仅在 JSON 后端支持（Neo4j 4.2 无内置 BM25）；"
            "图谱后端请走 MATCHES 关系"
        )

    def idf(self, term):
        raise NotImplementedError("BM25 仅在 JSON 后端支持")


def graph_ancient_candidates(syndrome_id: str, limit: int = 100) -> list[dict]:
    """取该证型的候选方，按 rank（= total 降序）升序，与静态索引完全一致。

    边上分两类关系：TCM_MATCHES 是 evidence 达标的**强映射**（证型↔方剂的
    「匹配关系」），TCM_CANDIDATE_FOR 是候选池成员。默认取两者全集，保证
    两个后端输出逐条一致；只查强映射时把关系类型限定为 TCM_MATCHES 即可——
    「跨证型共推方」这类图谱查询应只走 MATCHES，才不会被泛方污染。
    """
    return cypher(
        "MATCH (s:TCM_Syndrome {syndrome_id:$sid})"
        "-[m:TCM_MATCHES|TCM_CANDIDATE_FOR]->(f:TCM_Formula) "
        "RETURN m.name AS name, m.composition AS composition, m.source AS source, "
        "m.usage AS usage, m.authority AS authority, m.function AS function, "
        "m.total AS total, m.reasons AS reasons "
        "ORDER BY m.rank ASC LIMIT $k", sid=syndrome_id, k=limit)
