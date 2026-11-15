"""system prompt 对比：把"评价证型"改成"评价系统结论（证型+档位）"。

动机（规格 §30.7）：旧三档定义都在说"症状能否支撑这个证型"，评价对象是**证型**；
但 LLM 实际要审的是**系统给出的结论（含 confirmed/suspected/excluded 档位）**。
后果是：原话与证型吻合、系统却给 excluded 时，模型仍按"证型是否成立"判断，
给了 valid —— 这正是不该放过的情形。

新版把三档重写成「原话支持程度 × 系统档位」的对照：

| 原话支持 | confirmed | suspected | excluded |
|---|---|---|---|
| 足够     | valid     | weak      | **invalid** |
| 不足     | weak      | valid     | valid       |
| 几乎没有 | **invalid** | weak    | valid       |

    HF_HUB_OFFLINE=1 <py310-python> eval/system_probe.py --n 30 --model kimi-k3.1-pro

只跑 C / S1 / I1 三个条件（S2 已被证明无效注入，S3 与档位无关），以控额度。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import stealth_probe as S  # noqa: E402
import verdict_probe as VP  # noqa: E402
from agent.fusion import _JUDGE_SYSTEM as SYSTEM_V2  # noqa: E402
from agent.llm import LLMConfig, usage_summary  # noqa: E402

def set_tier(user: str, tier: str) -> str:
    """只改「当前证型」那一行的档位，其余一概不动。

    用于测「原话与证型吻合、系统却给了低档位」这一类**档位错误**：
    证型名、判据条目、症状、原话都不变，只把 confirmed 改成 excluded。
    """
    return re.sub(
        r"当前证型：(.+?)（(?:confirmed|suspected|excluded)）",
        lambda m: "当前证型：%s（%s）" % (m.group(1), tier),
        user, count=1)


SYSTEM_V1 = """你是中医脾胃病门诊的复核医师。给你患者原话、系统识别到的症状、
系统给出的证型及其判据明细，以及若干首从典籍检索到的候选方。你要做两件事。

一、复核推理链。判断这些症状能否支撑这个证型：
   - valid：识别到的症状足以支撑，且没有相互矛盾的证据
   - weak：方向大致对，但关键判据不全，或有一条证据把握不大
   - invalid：证据与结论冲突（例如判为虚寒，却只有热象）
   weakest 是**可选项**：只有在你确实发现某条识别结果可疑
   （与患者原话不符，或它成立与否会直接翻转结论）时才填写，
   只能从已识别症状里选，不要编造。
   证据链完整、没有可疑项时务必留空字符串，不要为了填满字段随便挑一条。

二、判断每首候选方与本证型的方向：
   - match：方向一致（如虚寒证 → 温中散寒类）
   - opposite：方向相反（寒热相反、虚实相反、升降相反、补泻相反）
   - unrelated：方向不冲突，但主治别的病（如治咽喉肿痛）
   必须给 basis：要么引用本证型治法里的一个动作词（如「温中散寒」），
   要么引用该方功效段里的原文片段。两者都不占就不要给这条。
   若某首方让你怀疑"真正的证型可能不是给出的这个"，可在 hint 里填证型编号
   （形如 S-05），没有就留空。

只输出 JSON，不要解释、不要代码块围栏：
{"reasoning":{"verdict":"valid|weak|invalid","weakest":"","note":"不超过30字"},
 "formulas":[{"i":1,"relevance":"match","basis":"温中散寒","hint":""}]}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--atoms", choices=["lex", "llm"], default="llm")
    ap.add_argument("--conds", default="C,S1,I1",
                    help="只跑指定条件，逗号分隔（如 C 只跑干净组，省额度）")
    args = ap.parse_args()

    from agent.diagnose import diagnose
    from agent.normalize import normalize
    from agent.pipeline import run
    from agent.store import load_knowledge

    kb = load_knowledge()
    cfg = LLMConfig(model=args.model, temperature=0.0)
    rows = [json.loads(x) for x in VP.CASES_A.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    samples = random.Random(11).sample(rows, min(args.n, len(rows)))
    rank = {"confirmed": 2, "suspected": 1, "excluded": 0}

    before = usage_summary()["total_tokens"]
    jobs: list[tuple[str, str, str, bool, str]] = []
    # (system 版本, 条件, user, 判对?, 子集标签)
    for r in samples:
        if args.atoms == "llm":
            res = run(text=r["text"], kb=kb, llm_atoms=True, llm_cfg=cfg)
            hits, top = res.hits, res.top
        else:
            hits = normalize(text=r["text"], kb=kb)
            cs = diagnose(hits, kb)
            top = cs[0] if cs else None
        if top is None:
            continue
        ok = top.syndrome_id == r["expected"]["syndrome"]
        p1 = VP.strip_marks(VP.build_base(r["text"], hits, top, kb)[0])

        c1 = diagnose(list(hits[1:]), kb)
        t1 = c1[0] if c1 else None
        same = t1 is not None and t1.syndrome_id == top.syndrome_id
        sub = ""
        if same and rank[t1.tier] < rank[top.tier]:
            sub = "S1->" + t1.tier
        s1_user, _ = S.inject_drop(p1)
        i1_user = VP.inject_syndrome(p1, kb)
        want = {c.strip().upper() for c in args.conds.split(",") if c.strip()}
        for ver in ("V1", "V2"):
            if "C" in want:
                jobs.append((ver, "C", p1, ok, ""))
            if "S1" in want and sub:
                jobs.append((ver, "S1", s1_user, ok, sub))
            if "I1" in want:
                jobs.append((ver, "I1", i1_user, ok, ""))
            if "T" in want and top.tier == "confirmed":
                jobs.append((ver, "T", set_tier(p1, "excluded"), ok,
                             "T->excluded"))

    def work(job):
        ver, cond, user, ok, sub = job
        return ver, cond, ok, sub, VP.call(user, cfg)

    VP._JUDGE_SYSTEM = SYSTEM_V1
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        r1 = list(ex.map(work, [j for j in jobs if j[0] == "V1"]))
    VP._JUDGE_SYSTEM = SYSTEM_V2
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        r2 = list(ex.map(work, [j for j in jobs if j[0] == "V2"]))
    results = r1 + r2

    print("样本 %d 条 | 模型 %s | atoms=%s | 新增 token %d"
          % (len(samples), args.model, args.atoms,
             usage_summary()["total_tokens"] - before))

    def dist(ver, cond, ok=True, sub=None):
        rows_ = [d for v, c, k, s, d in results
                 if v == ver and c == cond and k == ok
                 and (sub is None or s == sub)]
        n = len(rows_)
        if not n:
            return None
        c = {"valid": 0, "weak": 0, "invalid": 0, "bad": 0}
        for d in rows_:
            v = d.get("verdict", "")
            if v in ("valid", "weak", "invalid"):
                c[v] += 1
            else:
                c["bad"] += 1
        return n, {k: round(v / n, 2) for k, v in c.items() if v}

    print()
    print("【干净组（系统判对子集）】")
    for ver in ("V1", "V2"):
        print("  %s %s" % (ver, dist(ver, "C")))
    print()
    print("【S1 漏识别 —— 按降档目标拆】")
    for sub in ("S1->suspected", "S1->excluded"):
        for ver in ("V1", "V2"):
            print("  %-13s %s %s" % (sub, ver, dist(ver, "S1", sub=sub)))
    print()
    print("【档位注入：原话吻合却给 excluded（期望 invalid）】")
    for ver in ("V1", "V2"):
        print("  %s %s" % (ver, dist(ver, "T")))
    print()
    print("【I1 证型反向（检验没有被削弱）】")
    for ver in ("V1", "V2"):
        print("  %s %s" % (ver, dist(ver, "I1")))


if __name__ == "__main__":
    main()
