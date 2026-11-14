"""图谱后端适配器（原型验证阶段）。

driver 延迟导入：backend="json" 时不会加载 neo4j 包，默认路径保持零第三方依赖。
凭据只从环境变量读取，不写入任何文件。设计见 docs/superpowers/specs/2026-11-14-neo4j-migration-design.md。
"""

from __future__ import annotations

import os
from pathlib import Path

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
