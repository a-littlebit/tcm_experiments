"""静态古籍方索引的加载与版本校验（在线侧，纯标准库）。

索引由 etl/build_ancient_index.py 在离线侧构建。在线只读 JSON，
不加载模型、不引入 numpy。索引缺失/损坏/版本戳不符时返回 None，
由 rank_ancient 回退到现有 BM25 路径。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / ".cache" / "ancient_index.json"

SOURCES = {
    "syndromes": ROOT / "knowledge" / "syndromes.json",
    "l1_symptoms": ROOT / "knowledge" / "l1_symptoms.json",
    "herb_properties": ROOT / "knowledge" / "herb_properties.json",
    "syndrome_function_map": ROOT / "knowledge" / "syndrome_function_map.json",
    "corpus": ROOT / ".cache" / "corpus.jsonl",
    "builder": ROOT / "etl" / "build_ancient_index.py",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_index() -> tuple[dict | None, str]:
    """返回 (索引, 状态说明)。索引可用时状态为 'ok'，否则说明回退原因。"""
    if not INDEX_PATH.exists():
        return None, "静态索引不存在（未运行离线构建），回退 BM25"
    try:
        index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return None, f"静态索引损坏（{type(e).__name__}），回退 BM25"

    if index.get("version") != "1.0":
        return None, f"静态索引版本 {index.get('version')} 不兼容，回退 BM25"

    hashes = index.get("source_hashes") or {}
    for key, path in SOURCES.items():
        if not path.exists():
            return None, f"源文件 {key} 缺失，回退 BM25"
        if hashes.get(key) != _digest(path):
            return None, f"{key} 已变更、静态索引过期，回退 BM25（请重跑离线构建）"

    syn = index.get("syndromes")
    if not isinstance(syn, dict) or not syn:
        return None, "静态索引内容为空，回退 BM25"
    return index, "ok"
