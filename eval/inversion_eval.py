"""门控与评分一致性审计：统计 confirmed / suspected 候选对的逆序率。

口径
----
- 55 例 gold，完整链路，规则归一（``use_llm=False``）。
- 候选对：同一病例内，一个是 confirmed、一个是 suspected。
- 逆序：suspected.score > confirmed.score。
- 同时检查：纯分数排序是否改变 Top-1，以及 Top-1 是否与期望证型一致。

这不是临床验证，只用于回答「评分排序是否系统性违背指南档位」。
``no_gating`` 只改排序优先级，``top`` 仍过滤 ``excluded``，因此本脚本
不测「正确答案被 excluded 误杀」；那需要单独的 false-block 审计。

用法
----
    uv run python eval/inversion_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from agent.models import AblationConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES = ROOT / "eval" / "cases.jsonl"


def main() -> None:
    kb = load_knowledge()
    cases = [
        json.loads(line)
        for line in CASES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total_pairs = 0
    inverted_pairs = 0
    cases_with_inversion: list[str] = []
    detail_rows: list[dict] = []
    top1_changed: list[tuple[str, str | None, str | None]] = []
    top1_mismatch: list[tuple[str, str, str, str]] = []

    for case in cases:
        result = run(
            text=case.get("text", ""),
            clicked=case.get("clicked") or [],
            modality=case.get("modality") or None,
            ablation=AblationConfig(),
            use_llm=False,
            kb=kb,
        )
        confirmed = [c for c in result.candidates if c.tier == "confirmed"]
        suspected = [c for c in result.candidates if c.tier == "suspected"]

        case_pairs = 0
        case_inv = 0
        examples: list[str] = []
        for a, b in combinations(confirmed + suspected, 2):
            if {a.tier, b.tier} != {"confirmed", "suspected"}:
                continue
            c = a if a.tier == "confirmed" else b
            s = b if a.tier == "confirmed" else a
            case_pairs += 1
            if s.score > c.score:
                case_inv += 1
                if len(examples) < 3:
                    examples.append(
                        f"{s.name}(suspected,{s.score:.3f}) > "
                        f"{c.name}(confirmed,{c.score:.3f})"
                    )

        total_pairs += case_pairs
        inverted_pairs += case_inv
        if case_inv:
            cases_with_inversion.append(case["id"])
            detail_rows.append({
                "id": case["id"],
                "pairs": case_pairs,
                "inverted": case_inv,
                "examples": examples,
            })

        non_excluded = [c for c in result.candidates if c.tier != "excluded"]
        score_only_top = max(non_excluded, key=lambda c: c.score) if non_excluded else None
        gated_top = result.top
        if (gated_top.syndrome_id if gated_top else None) != (
            score_only_top.syndrome_id if score_only_top else None
        ):
            top1_changed.append((
                case["id"],
                gated_top.syndrome_id if gated_top else None,
                score_only_top.syndrome_id if score_only_top else None,
            ))

        expected = (case.get("expected") or {}).get("syndrome")
        if expected and gated_top and gated_top.syndrome_id != expected:
            top1_mismatch.append((
                case["id"], expected, gated_top.syndrome_id, gated_top.tier
            ))

    print(f"cases={len(cases)}")
    print(f"confirmed-suspected pairs={total_pairs}")
    print(f"inverted pairs={inverted_pairs}")
    print(
        f"pair inversion rate={inverted_pairs / total_pairs:.4f}"
        if total_pairs else "pair inversion rate=n/a"
    )
    print(f"cases with any inversion={len(cases_with_inversion)}/{len(cases)}")
    print("case ids:", ", ".join(cases_with_inversion) or "无")
    print(f"top1 changed by score-only sort={len(top1_changed)}")
    for row in top1_changed:
        print("  changed:", row)
    print(f"gated top1 != expected={len(top1_mismatch)}")
    for row in top1_mismatch:
        print("  mismatch:", row)

    print("\n逆序案例：")
    for row in detail_rows:
        print(f"- {row['id']}: {row['inverted']}/{row['pairs']} 对逆序")
        for ex in row["examples"]:
            print(f"    {ex}")


if __name__ == "__main__":
    main()
