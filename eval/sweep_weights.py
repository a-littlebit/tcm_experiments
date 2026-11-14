"""融合权重扫参：按 anchors 召回 + 他科方占比挑一组参数。

    uv run python eval/sweep_weights.py

每组配置都真实重建一次索引（conda py310 + GPU），因此慢（约 20 秒/组）。
结果只写到 .tmp/，不动正式索引。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY310 = "D:/workspace/env/miniconda3/envs/py310/python.exe"
TMP_IDX = ROOT / ".tmp" / "sweep_index.json"

sys.path.insert(0, str(ROOT / "eval"))
from recall_eval import evaluate_index  # noqa: E402

CONFIGS = [
    {"ctx_weight": 1.0},
    {"ctx_weight": 0.6},
    {"ctx_weight": 0.4},
    {"ctx_weight": 0.25},
    {"ctx_weight": 0.4, "w_comp": 0.40},
    {"ctx_weight": 0.25, "w_comp": 0.40},
    {"ctx_weight": 0.4, "w_comp": 0.40, "sem_gate": 0.65},
    {"ctx_weight": 0.25, "w_comp": 0.40, "sem_gate": 0.65},
]


def build(cfg: dict) -> dict:
    cmd = [PY310, str(ROOT / "etl" / "build_ancient_index.py"),
           "--out", str(TMP_IDX)]
    for k, v in cfg.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-600:])
    return json.loads(TMP_IDX.read_text(encoding="utf-8"))


def main() -> None:
    docs = {d["name"]: d for d in
            (json.loads(l) for l in (ROOT / ".cache" / "corpus.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip())}
    map_doc = json.loads((ROOT / "knowledge" / "syndrome_function_map.json").read_text(
        encoding="utf-8"))

    print(f"{'配置':<44} {'top5':>7} {'top20':>7} {'top100':>7} {'他科5':>7} {'他科20':>7}")
    print("-" * 88)
    rows = []
    for cfg in CONFIGS:
        idx = build(cfg)
        r = evaluate_index(idx, docs, map_doc)
        label = " ".join(f"{k}={v}" for k, v in cfg.items())
        print(f"{label:<44} {r['hit5']:>3d}/{r['total']:<3d} {r['hit20']:>3d}/{r['total']:<3d} "
              f"{r['hit100']:>3d}/{r['total']:<3d} {r['other5_pct']:>6.2f}% {r['other20_pct']:>6.2f}%")
        rows.append((cfg, r))
    best = max(rows, key=lambda x: (x[1]["hit20"], -x[1]["other5_pct"]))
    print(f"\n按 top20 召回最优：{best[0]}")
    print("  " + json.dumps(best[1], ensure_ascii=False))


if __name__ == "__main__":
    main()
