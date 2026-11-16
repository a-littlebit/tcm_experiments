"""验证破平规则：strong 长尾时，取到的前 3 首是否比落选的更好。

用弱监督指标（构造式 gold 判据原子的功效段覆盖数）比较：
  - selected：按生产破平规则排序后落地的前 3 首
  - rejected：同例中判为 strong_match 但没被取到的方

只看 strong_match 数 > 3 的"长尾例"——短尾没有落选项，无从比较。

    HF_HUB_OFFLINE=1 <py310-python> eval/ranking_probe.py --n 30 --model kimi-k3.1-pro
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import coverage_probe as CP  # noqa: E402
from agent.ancient_semantic import recall  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.fusion import (  # noqa: E402
    _JUDGE_SYSTEM, _judge_prompt, _strip_fence, chat, validate_judge,
)
from agent.llm import LLMConfig, usage_summary  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.store import load_knowledge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()

    kb = load_knowledge()
    cfg = LLMConfig(model=args.model, temperature=0.0)
    rows = [json.loads(x) for x in
            (ROOT / "eval/e2e/cases_a.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    samples = random.Random(11).sample(rows, min(args.n, len(rows)))
    before = usage_summary()["total_tokens"]

    jobs = []
    for r in samples:
        hits = normalize(text=r["text"], kb=kb)
        cs = diagnose(hits, kb)
        top = cs[0] if cs else None
        if top is None:
            continue
        cand, _ = recall(r["text"], hits, top, kb)
        c15 = [{"name": x["name"], "function": x.get("function", "")} for x in cand[:15]]
        jobs.append((r, hits, top, c15, cand))

    def work(job):
        r, hits, top, c15, cand = job
        user = _judge_prompt(r["text"], hits, top, c15, kb)
        raw = chat([{"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user}], cfg)
        try:
            d = json.loads(_strip_fence(raw))
        except (json.JSONDecodeError, TypeError):
            return []
        atom_names = {getattr(h, "name", h) for h in hits}
        outcome = validate_judge(d, c15, top, kb, atom_names)
        if outcome is None:
            return []

        sem = {x["name"]: float(x.get("sem", 0.0)) for x in cand}
        gold = CP.gold_atoms(r, kb)
        items = []
        for v in outcome.verdicts:
            if v.relevance not in ("strong_match", "match"):
                continue
            fn = next((x.get("function", "") for x in c15 if x["name"] == v.name), "")
            items.append({
                "name": v.name,
                "rel": v.relevance,
                "basis_from_treatment": v.basis_from_treatment,
                "sem": sem.get(v.name, 0.0),
                "cov": CP.coverage(fn, gold, kb),
                "gold_n": len(gold),
            })
        # 生产破平规则：程度 > basis > -sem
        items.sort(key=lambda x: (
            0 if x["rel"] == "strong_match" else 1,
            0 if (not x["basis_from_treatment"]) else 1,
            -x["sem"],
        ))
        return items

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(work, jobs))

    selected, rejected_strong, rejected_match = [], [], []
    long_tail_cases = 0
    for items in results:
        strong_n = sum(1 for x in items if x["rel"] == "strong_match")
        if strong_n > args.limit:
            long_tail_cases += 1
        for i, x in enumerate(items):
            if i < args.limit:
                selected.append(x)
            elif x["rel"] == "strong_match":
                rejected_strong.append(x)
            else:
                rejected_match.append(x)

    print("样本 %d 条 | 模型 %s | 上限 %d | 新增 token %d"
          % (len(samples), args.model, args.limit,
             usage_summary()["total_tokens"] - before))
    print("strong 长尾例（strong > %d）：%d / %d" % (args.limit, long_tail_cases, len(results)))
    print()
    for tag, xs in (("选中（前 %d）" % args.limit, selected),
                    ("落选 strong", rejected_strong),
                    ("落选 match", rejected_match)):
        if not xs:
            continue
        covs = [x["cov"] for x in xs]
        print("  %-14s n=%3d  覆盖均值 %.2f  中位 %.1f  ≥1 %.0f%%  sem均值 %.3f"
              % (tag, len(xs), statistics.mean(covs), statistics.median(covs),
                 100 * sum(1 for c in covs if c >= 1) / len(covs),
                 statistics.mean([x["sem"] for x in xs])))
    if selected and rejected_strong:
        d = statistics.mean([x["cov"] for x in selected]) - \
            statistics.mean([x["cov"] for x in rejected_strong])
        print("\n选中 − 落选strong 覆盖差：%+.2f" % d)
        print("判据：为正说明破平规则选到了更贴合 gold 的方；为负说明选反了。")


if __name__ == "__main__":
    main()
