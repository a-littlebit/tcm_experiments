"""A 方案验证：给 match 加 strong_match 档，会不会把殷勤转移到最高档。

V1 = 生产当前三档（match / opposite / unrelated）
V2 = 四档，新增 strong_match：方向一致 **且** 该方功效段里有明确对应患者
     原话症状的表述。要求 basis 引用功效段原文的具体片段。

判据（写实验前先定，避免事后找解释）：
  - strong_match ≤ 40%  → 有区分度，A 可行
  - strong_match ≥ 60%  → 殷勤转移到最高档，转 B（sem 程序分档）
  - 40–60%             → 看 strong 的 basis 质量再定

    HF_HUB_OFFLINE=1 <py310-python> eval/relevance_probe.py --n 30 --model kimi-k3.1-pro
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import verdict_probe as VP  # noqa: E402
from agent.ancient_semantic import recall  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.fusion import _JUDGE_SYSTEM as V1, _judge_prompt, _strip_fence, chat  # noqa: E402
from agent.llm import LLMConfig, usage_summary  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

OLD_PART2 = """二、判断每首候选方与本证型的方向：
   - match：方向一致（如虚寒证 → 温中散寒类）
   - opposite：方向相反（寒热相反、虚实相反、升降相反、补泻相反）
   - unrelated：方向不冲突，但主治别的病（如治咽喉肿痛）
   必须给 basis：要么引用本证型治法里的一个动作词（如「温中散寒」），
   要么引用该方功效段里的原文片段。两者都不占就不要给这条。
   若某首方让你怀疑"真正的证型可能不是给出的这个"，可在 hint 里填证型编号
   （形如 S-05），没有就留空。"""

NEW_PART2 = """二、判断每首候选方与本证型的方向，分四档（由高到低）：
   - strong_match：方向一致，**且**该方功效段里有明确对应患者原话所述症状
     的表述——你能说出"原话里的哪个症状"对应"功效段里的哪句话"。
     注意：只是措辞相近、语气相似（如"老是""隐隐"）不算；
     必须是实际症状或体征的对应。
   - match：方向一致（如虚寒证 → 温中散寒类），但原话里的具体症状在
     该方功效段里找不到明确对应，只是治法方向对。
   - opposite：方向相反（寒热相反、虚实相反、升降相反、补泻相反）
   - unrelated：方向不冲突，但主治别的病（如治咽喉肿痛）

   basis 的硬要求：
   - strong_match 的 basis **必须引用该方功效段里那条具体原文片段**，
     不能只写治法动作词；写不出具体片段就不要给 strong_match。
   - match / opposite / unrelated 的 basis 仍是二选一：治法动作词或功效段原文。
   若某首方让你怀疑"真正的证型可能不是给出的这个"，可在 hint 里填证型编号
   （形如 S-05），没有就留空。"""

V2 = V1.replace(OLD_PART2, NEW_PART2)
assert V2 != V1, "四档 prompt 替换失败"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    kb = load_knowledge()
    cfg = LLMConfig(model=args.model, temperature=0.0)
    rows = [json.loads(x) for x in VP.CASES_A.read_text(encoding="utf-8").splitlines()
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
        user = _judge_prompt(r["text"], hits, top, c15, kb)
        jobs.append((user, cand))

    def work(job):
        user, cand = job
        out = {}
        for tag, sysmsg in (("V1", V1), ("V2", V2)):
            raw = chat([{"role": "system", "content": sysmsg},
                        {"role": "user", "content": user}], cfg)
            try:
                d = json.loads(_strip_fence(raw))
            except (json.JSONDecodeError, TypeError):
                continue
            fs = d.get("formulas") or []
            out[tag] = [(str(v.get("relevance", "?")),
                         str(v.get("basis", "") or "")) for v in fs]
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(work, jobs))

    for tag in ("V1", "V2"):
        rel = collections.Counter()
        basis_len = collections.defaultdict(list)
        per = []
        for out in results:
            fs = out.get(tag) or []
            rel.update(r for r, _ in fs)
            per.append(sum(1 for r, _ in fs if r == "match"
                           or r == "strong_match"))
            for r, b in fs:
                if r in ("match", "strong_match"):
                    basis_len[r].append(len(b))
        n = sum(rel.values()) or 1
        print(f"【{tag}】判定 {n} 条 | " + " / ".join(
            f"{k} {v} ({v/n:.0%})" for k, v in rel.most_common()))
        for r, lens in basis_len.items():
            if lens:
                print(f"    {r} basis 长度：中位 {sorted(lens)[len(lens)//2]}，"
                      f">12字 {sum(1 for x in lens if x>12)}/{len(lens)}")
        if per:
            print(f"    每例正向判定数：中位 {sorted(per)[len(per)//2]}，"
                  f"max {max(per)}")
    print("新增 token", usage_summary()["total_tokens"] - before)
    print("\n判据：strong_match ≤40% 有区分度（走 A）；≥60% 殷勤转移（转 B）。")


if __name__ == "__main__":
    main()
