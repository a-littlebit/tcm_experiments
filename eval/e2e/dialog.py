"""D 组：多轮问诊轨迹评测。

为什么需要这一组
----------------
A/B 组测的是"一次把症状说完"。真实门诊不是这样：患者先说最难受的一两点，
医生追问，患者再补充。而单轮数据已经证明 —— 每句平均 1.65 个症状，
判据要 4 项，**不追问就定不了证**。所以多轮是端到端唯一走得通的形态。

模拟器怎么造
------------
- **隐藏真值**：采样时确定的证型与完整症状集（`sampled.json`），患者"心里有数"。
- **开场**：只说出 1–2 个最突出的症状（`open_text.jsonl`）。
- **应答**：系统问某个判据项时，若该项的原子落在隐藏集里 → 用一句口语肯定
  （`answer_text.jsonl`，每个判据项预生成一句）；否则不补充任何信息。
- **不重复问**：`run(asked=...)` 让系统跳过已问过的项，这是多轮的前提 ——
  原实现每次追问都是无状态的，同一句话会问第二遍。

判分
----
- **定证率**：N 轮内是否产出方剂
- **定证正确**：产出的首推证型是否等于隐藏真值
- **轮数**：花了几轮

已知局限
--------
应答用的是"预生成的一句口语"，不是现场生成，所以措辞固定；
同一个判据项在不同病例里回答一模一样。这会略微高估系统表现
（措辞稳定 = 更容易被识别），不影响"轮数是否够、结论是否正确"的判断。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm import LLMConfig  # noqa: E402
from agent.pipeline import run  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

E2E = ROOT / "eval" / "e2e"
MAX_TURNS = 6
PER_TURN = 2          # 每轮最多问两个问题，模拟真实节奏


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def simulate(case: dict, kb, item_atoms: dict, item_ans: dict, opening: str,
             cfg, max_turns: int = MAX_TURNS, min_atoms: int = 3,
             min_gap: float | None = None, explore: int = 0) -> dict:
    hidden = set(case["atoms"])
    text = opening
    asked: set[str] = set()
    turns = 0
    for turns in range(1, max_turns + 1):
        res = run(text=text, kb=kb, llm_atoms=True, llm_cfg=cfg, asked=asked,
                  min_confirmed_atoms=min_atoms, min_score_gap=min_gap, explore=explore)
        if res.recommendations:
            return {"id": case["id"], "turns": turns, "got": res.top.syndrome_id,
                    "target": case["expected"]["syndrome"], "text": text, "reason": "出方"}
        qs = [q for q in res.followup if q not in asked][:PER_TURN]
        if not qs:
            return {"id": case["id"], "turns": turns, "got": None,
                    "target": case["expected"]["syndrome"], "text": text,
                    "reason": "无更多可问" if res.followup else "无候选"}
        for q in qs:
            asked.add(q)
            atoms = item_atoms.get(q) or []
            if set(atoms) & hidden:
                text = f"{text}；{item_ans.get(q, '')}"
    return {"id": case["id"], "turns": max_turns, "got": None,
            "target": case["expected"]["syndrome"], "text": text, "reason": "轮数用尽"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--min-atoms", type=int, default=3)
    ap.add_argument("--min-gap", type=float, default=None)
    ap.add_argument("--explore", type=int, default=0, help="每轮留几个探索性问题")
    args = ap.parse_args()

    kb = load_knowledge()
    cfg = LLMConfig(model=args.model, temperature=0.0)

    item_atoms = {r["item"]: r["atoms"] for r in json.loads(
        (E2E / "items.json").read_text(encoding="utf-8"))}
    item_ans = {r["id"]: r["text"] for r in _load_jsonl(E2E / "answer_text.jsonl")}
    # answer_text 用 I001… 编号，这里换成「判据项 → 回答」
    idx = {r["id"]: r["item"] for r in json.loads(
        (E2E / "answer_batch.json").read_text(encoding="utf-8"))}
    ans_by_item = {idx[i]: t for i, t in item_ans.items() if i in idx}

    cases = {r["id"]: r for r in (json.loads(x) for x in
                                  (E2E / "cases_a.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    openings = {r["id"]: r["text"] for r in _load_jsonl(E2E / "open_text.jsonl")}

    out = []
    for cid, opening in openings.items():
        if cid not in cases:
            continue
        out.append(simulate(cases[cid], kb, item_atoms, ans_by_item, opening, cfg,
                            min_atoms=args.min_atoms, min_gap=args.min_gap,
                            explore=args.explore))

    n = len(out)
    solved = [r for r in out if r["got"]]
    right = [r for r in solved if r["got"] == r["target"]]
    print(f"样本 {n} | 定证 {len(solved)}（{len(solved)/n:.0%}）| 定证正确 {len(right)}（{len(right)/n:.0%}）")
    if solved:
        print(f"平均轮数（定证者）{sum(r['turns'] for r in solved)/len(solved):.2f}"
              f" | 未定证者平均用满 {MAX_TURNS} 轮")
    from collections import Counter
    print("未定证原因:", dict(Counter(r["reason"] for r in out if not r["got"])))
    if args.show:
        print("\n明细：")
        for r in out[:args.show]:
            mark = "✓" if r["got"] == r["target"] else ("✗" if r["got"] else "—")
            print(f"  {mark} {r['id']} {r['turns']}轮 {r['reason']} got={r['got']} target={r['target']}")
    (E2E / "dialog_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
