"""快照：BGE 的 ONNX 运行时嵌入器。

SNAPSHOT 抄自 ``tcm_inference_backend@ee0ca18``
``src/tcm_inference/retrieval/onnx_embed.py``，2026-12-01。

为什么抄 ONNX 版而不是用本仓 ``agent/embed.py`` 的 sentence-transformers：
线上跑的就是这一份，pooling 取 CLS + L2 归一。两个实现给出的向量不一定逐位
相同，用同一份才能让实验数字和线上对得上。

不要在这里改逻辑。上游变了要重新抄，见同目录 ``README.md``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_BATCH_SIZE = 32
# 2C2G：把线程钉在 2，避免 ORT 默认按逻辑核数开线程导致内存与切换开销。
DEFAULT_THREADS = 2


def _resolve_model(model_path: str | Path) -> Path:
    """接受 ``model.onnx`` 文件，或导出产物的目录（目录内取 ``model.onnx``）。"""
    path = Path(model_path)
    if path.is_dir():
        path = path / "model.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"ONNX 模型不存在: {path}")
    return path


def _resolve_tokenizer(
    model_path: Path, tokenizer_path: str | Path | None
) -> Path:
    """未显式指定时，按导出约定从模型同目录取 ``tokenizer.json``。"""
    path = Path(tokenizer_path) if tokenizer_path else model_path.parent / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer.json 不存在: {path}")
    return path


class OnnxEmbeddings:
    """实现 ``Embedder`` 协议（``embed_documents`` / ``embed_query``）。"""

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path | None = None,
        max_length: int = 512,
        batch_size: int = DEFAULT_BATCH_SIZE,
        intra_op_num_threads: int = DEFAULT_THREADS,
    ) -> None:
        self.model_path = _resolve_model(model_path)
        self.tokenizer_path = _resolve_tokenizer(self.model_path, tokenizer_path)
        self.batch_size = max(1, int(batch_size))

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(intra_op_num_threads))
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self.session.get_inputs()}
        self.dim = int(self.session.get_outputs()[0].shape[-1])

    def _encode(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        feeds: dict[str, np.ndarray] = {
            "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.asarray(
                [e.attention_mask for e in encodings], dtype=np.int64
            ),
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.asarray(
                [e.type_ids for e in encodings], dtype=np.int64
            )
        feeds = {k: v for k, v in feeds.items() if k in self._input_names}

        hidden = self.session.run(None, feeds)[0]
        # CLS pooling：BGE 的句向量就是首 token 的隐状态。
        cls = np.asarray(hidden)[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        return cls / np.clip(norms, 1e-12, None)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            out.extend(self._encode(batch).tolist())
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0].tolist()
