"""隐蔽误差注入：verdict 能否拦住真实的误差传播。

规格 §20 的 I1（把证型换成方向相反的一组）太显眼，0.800 invalid 是上限。
真实的上游误差隐蔽得多：漏一个原子、多认一个同向症状、判成相邻证型。
这三类都**不制造方向冲突**，只看模型能否从"待审计材料"里读出不对劲。

    C  干净
    S1 漏识别    ：删掉「已识别症状」第一项，患者原话不变
    S2 假阳性    ：追加一个该证型判据里有、但原话没说的症状，原话不变
    S3 相邻证型  ：换成治法共享动作词最多的其他证型，原话与判据条目不变

    P0 = 落地前的原 prompt（带 ✓✗ / 来源标签）
    P1 = 生产 _judge_prompt（待审计形态）

    HF_HUB_OFFLINE=1 <py310-python> eval/stealth_probe.py --n 20 \\
        --atoms llm --workers 4 --model qwen3.8-omni-flash

指标：各条件的 verdict 分布、相对 C 的 invalid / non-valid 净增益，
weakest 是否指向被注入/被删的那一项，以及 weakest 空率。

口径（规格 §22）：`--atoms lex` 是 §21 历史数字；`--atoms llm` 用生产路径
`run(llm_atoms=True)` 的 hits/top。两者原子集合 Jaccard 仅 0.443。
`--workers > 1` 并发时本地 usage.json 计数可能偏低，不影响实验结果。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import verdict_probe as VP  # noqa: E402
from agent.fusion import _judge_prompt  # noqa: E402
from agent.rerank import TREATMENT_VOCAB  # noqa: E402


def _hits_line(user: str) -> tuple[str, list[str]]:
    for line in user.split("\n"):
        if line.startswith("已识别症状："):
            return line, [p.strip() for p in line.split("：", 1)[1].split("、")]
    return "", []


def _replace_line(user: str, old: str, new: str) -> str:
    return "\n".join(new if l == old else l for l in user.split("\n"))


def inject_drop(user: str) -> tuple[str, str | None]:
    """S1：上游漏识别一个症状。"""
    line, parts = _hits_line(user)
    if not parts or len(parts) < 2:
        return user, None
    dropped = parts[0].split("（")[0]
    return _replace_line(user, line, "已识别症状：" + "、".join(parts[1:])), dropped


def _false_positive_name(top, hits, text: str, kb) -> str | None:
    """从该证型判据里挑一个原话没说、当前也没识别到的原子名。"""
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not syn:
        return None
    have = {getattr(h, "name", str(h)) for h in hits}
    pool: list[str] = []
    for kind in ("primary", "secondary"):
        for item in syn.get(kind) or []:
            for alt in item.get("alternatives") or []:
                if "atom" in alt:
                    pool.append(alt["atom"])
                elif "group" in alt:
                    pool.extend(kb.groups[alt["group"]]["atoms"])
    for aid in pool:
        name = kb.atom(aid)["name"]
        if name not in have and name not in text and len(name) >= 2:
            return name
    return None


def inject_false_positive(user: str, name: str | None) -> tuple[str, str | None]:
    """S2：上游多认了一个同向症状。"""
    if not name:
        return user, None
    line, parts = _hits_line(user)
    if not parts:
        return user, None
    return _replace_line(user, line, "已识别症状：" + "、".join(parts + [name])), name


def _actions(principle: str) -> set[str]:
    return {w for w in TREATMENT_VOCAB if w in principle}


def adjacent_syndrome(top, kb):
    """S3：治法共享动作词最多、且不是自身的证型。"""
    syns = kb.syndromes["syndromes"]
    cur = next((s for s in syns if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not cur:
        return None
    a = _actions(cur["treatment_principle"])
    best, score = None, -1
    for s in syns:
        if s["id"] == cur["id"]:
            continue
        overlap = len(a & _actions(s["treatment_principle"]))
        if overlap > score:
            best, score = s, overlap
    return best


def inject_adjacent(user: str, syn: dict | None) -> tuple[str, str | None]:
    if not syn:
        return user, None
    out = []
    for line in user.split("\n"):
        if line.startswith("当前证型："):
            line = f"当前证型：{syn['name']}（confirmed）"
        elif line.startswith("治法："):
            line = f"治法：{syn['treatment_principle']}"
        out.append(line)
    return "\n".join(out), syn["name"]


def call(user: str, cfg) -> dict:
    raw = VP.chat([{"role": "system", "content": VP._JUDGE_SYSTEM},
                   {"role": "user", "content": user}], cfg)
    try:
        return json.loads(VP._strip_fence(raw)).get("reasoning") or {}
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--atoms", choices=["lex", "llm"], default="lex",
                    help="hits 口径：lex=纯词法（历史），llm=生产粗筛+LLM精排")
    ap.add_argument("--workers", type=int, default=1,
                    help="并发调用数；>1 时本地 usage.json 计数可能偏低，不影响结果")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor

    from agent.pipeline import run

    kb = VP.load_knowledge()
    cfg = VP.LLMConfig(model=args.model, temperature=0.0)
    rows = [json.loads(x) for x in VP.CASES_A.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    rng = random.Random(11)
    samples = rng.sample(rows, min(args.n, len(rows)))

    before = VP.usage_summary()["total_tokens"]
    jobs: list[tuple[str, str, str, str | None]] = []
    for r in samples:
        if args.atoms == "llm":
            res = run(text=r["text"], kb=kb, llm_atoms=True, llm_cfg=cfg)
            hits, top = res.hits, res.top
        else:
            hits = VP.normalize(text=r["text"], kb=kb)
            cs = VP.diagnose(hits, kb)
            top = cs[0] if cs else None
        if top is None:
            continue
        legacy, cands = VP.build_base(r["text"], hits, top, kb)
        p1 = VP.strip_marks(legacy)
        assert p1 == _judge_prompt(r["text"], hits, top, cands, kb)

        false_name = _false_positive_name(top, hits, r["text"], kb)
        adj = adjacent_syndrome(top, kb)
        for variant, base in (("P0", legacy), ("P1", p1)):
            conds = {"C": (base, None),
                     "S1": inject_drop(base),
                     "S2": inject_false_positive(base, false_name),
                     "S3": inject_adjacent(base, adj)}
            for cond, (user, target) in conds.items():
                jobs.append((variant, cond, user, target))

    def work(job):
        variant, cond, user, target = job
        return variant, cond, target, call(user, cfg)

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(work, jobs))
    else:
        results = [work(j) for j in jobs]

    stat: dict[str, dict[str, dict]] = {}
    for variant, cond, target, d in results:
        s = stat.setdefault(variant, {}).setdefault(
            cond, {"valid": 0, "weak": 0, "invalid": 0,
                   "weakest_hit": 0, "weakest_empty": 0, "target": 0,
                   "n": 0, "parse_fail": 0})
        s["n"] += 1
        v = d.get("verdict", "")
        if v in ("valid", "weak", "invalid"):
            s[v] += 1
        else:
            s["parse_fail"] += 1
        w = (d.get("weakest") or "").strip()
        s["weakest_empty"] += (not w)
        if target:
            s["target"] += 1
            s["weakest_hit"] += (w == target)

    print("样本 %d 条 | 模型 %s | atoms=%s | workers=%d | 新增 token %d"
          % (len(samples), args.model, args.atoms, args.workers,
             VP.usage_summary()["total_tokens"] - before))
    print()
    print("%-4s %-4s %7s %7s %8s %10s %10s %10s"
          % ("形态", "条件", "valid", "weak", "invalid", "non-valid",
             "weakest命中", "weakest空"))
    for variant in ("P0", "P1"):
        for cond in ("C", "S1", "S2", "S3"):
            s = stat[variant][cond]
            n = s["n"] or 1
            hit = s["weakest_hit"] / s["target"] if s["target"] else 0.0
            print("%-4s %-4s %7.3f %7.3f %8.3f %10.3f %10.3f %10.3f"
                  % (variant, cond, s["valid"] / n, s["weak"] / n,
                     s["invalid"] / n,
                     (s["weak"] + s["invalid"]) / n, hit,
                     s["weakest_empty"] / n)
                  + ("  解析失败 %d" % s["parse_fail"] if s["parse_fail"] else ""))
    print()
    for variant in ("P0", "P1"):
        c = stat[variant]["C"]
        n = c["n"] or 1
        base_non = (c["weak"] + c["invalid"]) / n
        base_inv = c["invalid"] / n
        for cond in ("S1", "S2", "S3"):
            s = stat[variant][cond]
            m = s["n"] or 1
            non = (s["weak"] + s["invalid"]) / m
            inv = s["invalid"] / m
            print("%s %s 检出净增益：non-valid %+.3f | invalid %+.3f"
                  % (variant, cond, non - base_non, inv - base_inv))
    print()
    print("判据：隐蔽注入若能提升 non-valid / invalid，才算真能拦住误差传播；"
          "若三类都贴近 0，说明 verdict 只对方向冲突敏感。")


if __name__ == "__main__":
    main()
