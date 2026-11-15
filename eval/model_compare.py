"""模型横向对比：同一批 dev 句、同一 prompt，只换模型。

目的：在烧额度之前先确定"哪个模型值得把 240 句全跑一遍"。
口径与 atom_eval 一致（原子级 P/R/F1），额外记录延迟与失败率。

用法
----
    uv run python eval/model_compare.py --n 44
    uv run python eval/model_compare.py --n 44 --models deepseek-v4.1-flash glm-5.3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm import LLMConfig, usage_summary  # noqa: E402
from agent.models import AblationConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "atom_extracting" / "labeled_all.jsonl"

MODELS = [
    "qwen3.8-omni-flash",
    "deepseek-v4.1-flash",
    "qwen3.8-27b",
    "deepseek-v4.1-flash-1017",
    "glm-5.3",
]


def sample(n: int) -> list[dict]:
    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev = sorted((r for r in rows if r["split"] == "dev"), key=lambda r: r["id"])
    # 等距抽样，保证覆盖各类
    step = max(1, len(dev) // n)
    return dev[::step][:n]


def evaluate(rows: list[dict], kb, model: str) -> dict:
    cfg = LLMConfig(model=model, temperature=0.0)
    before = usage_summary()
    tp = fp = fn = 0
    llm_hits = 0
    lat: list[float] = []
    degraded = 0
    for r in rows:
        t0 = time.time()
        res = run(text=r["text"], kb=kb, ablation=AblationConfig(no_ancient=True),
                  llm_atoms=True, llm_cfg=cfg)
        lat.append(time.time() - t0)
        if any("skip:error" in t for t in res.trace):
            degraded += 1
        pred = {h.atom_id for h in res.hits if h.source == "text"}
        exp = set(r["atoms"])
        tp += len(pred & exp)
        fp += len(pred - exp)
        fn += len(exp - pred)
        llm_hits += sum(1 for h in res.hits if h.match == "llm" and h.atom_id in exp)
    after = usage_summary()
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {
        "model": model,
        "n": len(rows),
        "P": round(p, 4), "R": round(rc, 4),
        "F1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
        "llm_correct": llm_hits,
        "degraded": degraded,
        "lat_avg": round(sum(lat) / len(lat), 2),
        "tok": after.get("total_tokens", 0) - before.get("total_tokens", 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=44)
    ap.add_argument("--models", nargs="*", default=MODELS)
    args = ap.parse_args()

    kb = load_knowledge()
    rows = sample(args.n)
    print(f"样本 {len(rows)} 句（dev 等距抽样）\n")
    print(f"{'model':26s} {'P':>6s} {'R':>6s} {'F1':>6s} {'LLM对':>6s} {'降级':>5s} {'延迟':>6s} {'tokens':>8s}")
    out = []
    for m in args.models:
        r = evaluate(rows, kb, m)
        out.append(r)
        print(f"{r['model']:26s} {r['P']:6.3f} {r['R']:6.3f} {r['F1']:6.3f} "
              f"{r['llm_correct']:6d} {r['degraded']:5d} {r['lat_avg']:5.1f}s {r['tok']:8d}")
    best = max(out, key=lambda x: (x["F1"], -x["lat_avg"]))
    print(f"\nF1 最高：{best['model']}")
    (ROOT / "eval" / "model_compare_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
