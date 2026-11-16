"""弱监督验证：strong_match 是否与"客观症状覆盖度"同向。

没有临床真值，用 cases_a 的构造式 gold 作代理标签：
样本是先采样某证型的判据项、再改写成口语，所以「该患者应该有哪些症状」
是有标签的。用知识库里的 l2_expansions / colloquial 查候选方功效段
覆盖了多少个 gold 判据原子，比较 strong_match / match / unrelated 三档。

这不是"证明正确"——模型和程序共用同一张同义词表，有循环；
只能验证"档位没有与客观覆盖度明显背离"。

    HF_HUB_OFFLINE=1 <py310-python> eval/coverage_probe.py --n 30 --model kimi-k3.1-pro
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

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from agent.ancient_semantic import recall  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.fusion import _JUDGE_SYSTEM, _judge_prompt, _strip_fence, chat  # noqa: E402
from agent.llm import LLMConfig, usage_summary  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.store import load_knowledge  # noqa: E402


def gold_atoms(case: dict, kb) -> set[str]:
    """构造式样本的 gold 判据原子（不看 LLM 识别结果）。"""
    sid = case["expected"]["syndrome"]
    syn = next((s for s in kb.syndromes["syndromes"] if s["id"] == sid), None)
    if not syn:
        return set()
    out: set[str] = set()
    for kind in ("primary", "secondary"):
        for item in syn.get(kind) or []:
            for alt in item.get("alternatives") or []:
                if "atom" in alt:
                    out.add(alt["atom"])
                elif "group" in alt:
                    g = kb.groups.get(alt["group"])
                    if g:
                        out.update(g.get("atoms") or [])
    return out


def atom_probes(aid: str, kb) -> set[str]:
    """一个原子的字面探针：本身名 + 古籍同义 + 口语说法。"""
    rec = kb.symptoms.get(aid)
    if not rec:
        return set()
    probes = {rec.get("name", "")}
    probes.update(rec.get("l2_expansions") or [])
    probes.update(rec.get("colloquial") or [])
    return {p.strip() for p in probes if p and len(p.strip()) >= 2}


def coverage(function: str, aids: set[str], kb) -> int:
    """功效段里命中了几个 gold 判据原子。"""
    return sum(1 for a in aids if any(p in function for p in atom_probes(a, kb)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--workers", type=int, default=4)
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
        jobs.append((r, hits, top, c15))

    def work(job):
        r, hits, top, c15 = job
        user = _judge_prompt(r["text"], hits, top, c15, kb)
        raw = chat([{"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user}], cfg)
        d = json.loads(_strip_fence(raw))
        out = []
        gold = gold_atoms(r, kb)
        for v in d.get("formulas") or []:
            i = int(v.get("i", 0)) - 1
            if not (0 <= i < len(c15)):
                continue
            rel = str(v.get("relevance", ""))
            cov = coverage(c15[i].get("function", ""), gold, kb)
            out.append((rel, cov, len(gold)))
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(work, jobs))

    by_rel = collections.defaultdict(list)
    for out in results:
        for rel, cov, _ in out:
            by_rel[rel].append(cov)

    print("样本 %d 条 | 模型 %s | 新增 token %d"
          % (len(samples), args.model,
             usage_summary()["total_tokens"] - before))
    print()
    print("gold 判据原子的功效段覆盖数（越大表示与构造式 gold 症状越吻合）")
    for rel in ("strong_match", "match", "opposite", "unrelated"):
        vals = by_rel.get(rel) or []
        if not vals:
            continue
        print("  %-13s n=%3d  均值 %.2f  中位 %.1f  ≥1的占比 %.0f%%"
              % (rel, len(vals), statistics.mean(vals),
                 statistics.median(vals),
                 100 * sum(1 for x in vals if x >= 1) / len(vals)))
    s = by_rel.get("strong_match", [])
    m = by_rel.get("match", [])
    u = by_rel.get("unrelated", [])
    print()
    if s and m:
        print("strong vs match 均值差：%+.2f" % (statistics.mean(s) - statistics.mean(m)))
    if m and u:
        print("match vs unrelated 均值差：%+.2f" % (statistics.mean(m) - statistics.mean(u)))
    print("\n判据：若两差值为正，档位与客观覆盖度同向；为负则背离。")


if __name__ == "__main__":
    main()
