"""进程内共享的 bge 编码器。

短清单（`atom_shortlist`）与典籍语义召回（`ancient_semantic`）都要把一段文本
编码成向量。各自持有一个 `SentenceTransformer` 会重复加载同一份权重（约 2GB），
在同时启用两条路径时尤其明显，故集中到这里。

不可用时抛 `ImportError`，由调用方捕获后回退 —— 不要返回 None，
那会让调用方误以为编码成功、却拿到空向量。
"""

from __future__ import annotations

import os
from pathlib import Path

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

_ENC = None


def _cached_snapshot() -> bool:
    """本地 HF 缓存里是否已有该模型。

    有就强制 `local_files_only=True`。否则 `SentenceTransformer(MODEL_NAME)`
    会先连 HuggingFace 校验版本——网络慢或被墙时**不报错、直接挂住**
    （实测离线加载 9s，联网 60s 仍未返回）。`Eval/channel_attribution` 就是
    因为这个白等了十几分钟。与 `etl/build_ancient_index.py` 那次卡死同源。
    """
    hub = Path(os.getenv("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    return (hub / ("models--" + MODEL_NAME.replace("/", "--"))).exists()


def encoder():
    """惰性加载。不在模块顶层 import，避免没有 torch 的环境直接崩。"""
    global _ENC
    if _ENC is None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        _ENC = SentenceTransformer(MODEL_NAME, device="cpu",
                                   local_files_only=_cached_snapshot())
    return _ENC


def encode(texts: list[str], normalize: bool = True):
    """批量编码。返回 numpy 数组（依赖由 sentence-transformers 一并带入）。"""
    return encoder().encode(texts, normalize_embeddings=normalize)
