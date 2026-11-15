"""构建典籍功效段向量索引（离线侧，需 py310 + numpy + sentence-transformers）。

    HF_HUB_OFFLINE=1 D:/workspace/env/miniconda3/envs/py310/python.exe \
        etl/build_ancient_func_index.py

产物（均不入库、可重建）：
    .cache/ancient_func_emb.npy    (N, 512) float16
    .cache/ancient_func_meta.json  行号 → 方名/功效段/出处/组成 + source_hashes

为什么只编码"形态清洗后"的池：全库 20,989 首混着大量他科方（小儿、咽喉、翻胃），
不做清洗时「橘红丸·小儿胃虚」会排进脾虚气滞的 top3。清洗后 14,835 首。

清洗逻辑直接复用 build_ancient_index.build_clean_pool，不复制一份词表 ——
两份词表迟早会分叉，而这类分叉在评测里表现为"同一个方时有时无"。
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


def all_anchors() -> set[str]:
    data = json.loads(MAP.read_text(encoding="utf-8"))
    return {a for row in data.get("syndromes", []) for a in (row.get("anchors") or [])}


def main() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = [json.loads(line) for line in
            CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    pool = BAI.build_clean_pool(docs, all_anchors())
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

    # 自检：向量行数与元数据条数必须一致，否则在线检索会整列错位
    assert emb.shape[0] == len(rows), f"{emb.shape[0]} != {len(rows)}"
    assert all(r["function"] for r in rows), "存在空功效段"
    print(f"写出 {emb.shape} 到 {OUT_EMB.name}，"
          f"{OUT_META.name} {OUT_META.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
