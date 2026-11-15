"""把子 agent 生成的口语文本与采样 gold 合并成端到端评测集。

gold 的来源不是标注，而是构造：每条样本在采样时就已经指定了目标证型，
生成侧（另一个 agent）只看到症状清单、看不到证型名，因此不存在"按答案写题"。

输出 `eval/e2e/cases_a.jsonl`，字段与 `eval/cases.jsonl` 对齐（syndrome /
formula_family / tier），便于复用同一套判分口径。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agent.rerank import guideline_formulas  # noqa: E402
from agent.store import load_knowledge  # noqa: E402


def main() -> int:
    kb = load_knowledge()
    sampled = {r["id"]: r for r in
               json.loads((ROOT / "eval" / "e2e" / "sampled.json").read_text(encoding="utf-8"))}

    texts: dict[str, str] = {}
    for i in (1, 2, 3):
        p = ROOT / "eval" / "e2e" / f"text_{i}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                texts[r["id"]] = r["text"]

    out = []
    for rid, s in sampled.items():
        text = texts.get(rid)
        if not text:
            continue
        fams = [f.name for f in guideline_formulas(s["target"], kb)]
        out.append({
            "id": rid,
            "text": text,
            "expected": {
                "syndrome": s["target"],
                "syndrome_name": s["target_name"],
                "formula_family": fams,
                "tier": "confirmed",
                "ambiguous": s["ambiguous"],
            },
            "atoms": s["atoms"],
            "note": "受控采样：目标证型由判据项采样确定，文本由独立 agent 改写",
        })

    p = ROOT / "eval" / "e2e" / "cases_a.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                 encoding="utf-8")
    print(f"写出 {len(out)} 条 → {p}")
    missing = [r["id"] for r in out if not r["expected"]["formula_family"]]
    if missing:
        print(f"注意：{len(missing)} 条无指南方 {missing[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
