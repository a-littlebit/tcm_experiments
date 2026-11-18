# -*- coding: utf-8 -*-
"""对生成的端到端用例做真实推理（py310 运行，需要 torch）。

输入 eval/e2e_seeds.jsonl（case↔image 一一对应），输出
eval/e2e_gen_pairs.jsonl，schema 与 e2e_pairs.jsonl 一致，便于 e2e_eval 复用。

    /d/workspace/env/miniconda3/envs/py310/python.exe eval/gen_pred_atoms.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.tongue_infer import infer_any_full  # noqa: E402

SEEDS = ROOT / "eval" / "e2e_seeds.jsonl"
CASES = ROOT / "eval" / "cases_gen.jsonl"
OUT = ROOT / "eval" / "e2e_gen_pairs.jsonl"


def main() -> None:
    seeds = [json.loads(l) for l in SEEDS.open(encoding="utf-8") if l.strip()]
    cases = [json.loads(l) for l in CASES.open(encoding="utf-8") if l.strip()]
    assert len(seeds) == len(cases), (len(seeds), len(cases))

    with OUT.open("w", encoding="utf-8") as f:
        for i, (s, c) in enumerate(zip(seeds, cases), 1):
            res = infer_any_full(s["image"], with_shape=True)
            pred = [{"atom_id": a["atom_id"], "confidence": a["confidence"]}
                    for a in res["atoms"]]
            f.write(json.dumps({
                "case_id": c["id"], "rank": 0, "d": 0, "pool": s["pool"],
                "image": s["image"], "gold": s["atoms"], "pred_atoms": pred,
            }, ensure_ascii=False) + "\n")
            if i % 15 == 0:
                print(f"  {i}/{len(seeds)}", flush=True)
    print(f"已写 {OUT}（{len(seeds)} 条，配对距离恒为 0）")


if __name__ == "__main__":
    main()
