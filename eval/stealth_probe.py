"""隐蔽误差注入：verdict 能否拦住真实的误差传播。

规格 §20 的 I1（把证型换成方向相反的一组）太显眼，0.800 invalid 是上限。
真实的上游误差隐蔽得多：漏一个原子、多认一个同向症状、判成相邻证型。
这三类都**不制造方向冲突**，只看模型能否从"待审计材料"里读出不对劲。

    C  干净
    S1 漏识别    ：删掉「已识别症状」第一项，患者原话不变
    S2 假阳性    ：追加一个该证型判据里有、但原话**在字面与语义上都没说**
                   的症状（连 colloquial / l2_expansions 一起查，
                   避免"排便困难 vs 拉不出来"这种假假阳性，规格 §25.4）
    S3 相邻证型  ：换成治法共享动作词最多、且药性方向不冲突的证型，
                   判据条目一起换；找不到就**跳过该样本**，不硬凑
                   （旧实现会退化成"证型列表第一个"，甚至选出方向相反的，
                   见规格 §25.3）

    P0 = 落地前的原 prompt（带 ✓✗ / 来源标签）
    P1 = 生产 _judge_prompt（待审计形态）

统计按「系统 Top-1 是否等于 expected」分两层：判对子集上的 non-valid
才是误杀，判错子集上的是模型正确发现系统错误（规格 §26）。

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
from agent.models import SymptomHit  # noqa: E402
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


def _already_spoken(aid: str, name: str, text: str, kb) -> bool:
    """该症状是否已在原话里以别的说法出现过。

    只查字面（`name not in text`）不够：患者说「拉不出来」，注入的
    「排便困难」在字面上没出现，但语义上已经表达了，模型自然不会觉得可疑。
    所以连口语说法与古籍同义词一起查（规格 §25.4）。
    """
    rec = kb.atom(aid)
    probes = [name]
    probes += list(rec.get("colloquial") or [])
    probes += list(rec.get("l2_expansions") or [])
    return any(p and len(p) >= 2 and p in text for p in probes)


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
        if len(name) < 2 or name in have:
            continue
        if _already_spoken(aid, name, text, kb):
            continue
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


_WARM = ("温中", "散寒", "温胃", "回阳", "温补", "温阳", "温肾", "温脾",
         "温经", "助阳", "益气", "补气", "健脾", "补中", "升阳")
_COOL = ("清热", "泻火", "泻热", "清化", "凉血", "凉", "滋阴", "养阴",
         "生津", "润燥", "清肠", "解毒")


def _polarity(principle: str) -> str:
    """粗略药性方向。只为排除"寒热相反"的配对，不是医学判断。

    「益气/健脾」归 warm 是权宜：否则气虚类会成为 neutral，
    与「清热润肠」共享"润肠/通便"时配不上对，实测出现过
    肺脾气虚→大肠燥热（规格 §25.3）。
    """
    if any(w in principle for w in _WARM):
        return "warm"
    if any(w in principle for w in _COOL):
        return "cool"
    return "neutral"


def adjacent_syndrome(top, kb):
    """S3：治法共享动作词最多、方向不相反、且**确实有共享词**的证型。

    旧实现用 `overlap > score`（初值 −1），交集为空时会选中证型列表里的
    第一个，实测出现过 肝郁脾虚→寒热错杂（共享 ∅）、
    脾肾阳虚（便秘）→大肠燥热（共享"润肠/通便"但寒热相反），
    见规格 §25.3。现在要求 overlap > 0、药性方向不冲突，
    并优先同方向的候选；找不到就返回 None，由调用方跳过该样本，不硬凑。

    注意这只保证"治法有共享动作词、药性不冲突"，**不等于临床相邻**，
    是词面定义的近似。
    """
    syns = kb.syndromes["syndromes"]
    cur = next((s for s in syns if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not cur:
        return None
    a = _actions(cur["treatment_principle"])
    pc = _polarity(cur["treatment_principle"])
    cands: list[tuple[int, bool, dict]] = []
    for s in syns:
        if s["id"] == cur["id"]:
            continue
        overlap = len(a & _actions(s["treatment_principle"]))
        if overlap <= 0:
            continue
        ps = _polarity(s["treatment_principle"])
        if pc != "neutral" and ps != "neutral" and pc != ps:
            continue
        cands.append((overlap, pc == ps, s))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], not x[1]))
    return cands[0][2]


def inject_adjacent(user: str, syn: dict | None) -> tuple[str, str | None]:
    """S3：连判据条目一起换，只保留患者原话与舌脉（同 I1）。"""
    if not syn:
        return user, None
    return VP.replace_syndrome_block(user, syn), syn["name"]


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
    ap.add_argument("--variants", default="P0,P1",
                    help="只跑指定形态，逗号分隔（如 P1 省一半额度）")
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
    jobs: list[tuple[str, str, str, str | None, bool]] = []
    # 注入有效性：先确认注入真的改变了证型，否则"模型没判 invalid"是正确行为。
    # 规格 §30：S2 的 30 次注入全部没改变证型，按原始分母算的检出率被稀释了。
    chk = {"n": 0, "s1_same": 0, "s1_drop": 0, "s1_chg": 0, "s2_same": 0, "s2_chg": 0}
    _rank = {"confirmed": 2, "suspected": 1, "excluded": 0}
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

        ok = top.syndrome_id == r["expected"]["syndrome"]
        false_name = _false_positive_name(top, hits, r["text"], kb)
        adj = adjacent_syndrome(top, kb)

        chk["n"] += 1
        c1 = VP.diagnose(list(hits[1:]), kb)
        t1 = c1[0] if c1 else None
        if t1 is not None and t1.syndrome_id == top.syndrome_id:
            chk["s1_same"] += 1
            if _rank[t1.tier] < _rank[top.tier]:
                chk["s1_drop"] += 1
        else:
            chk["s1_chg"] += 1
        if false_name:
            aid = next((a for a in kb.symptoms
                        if kb.atom(a)["name"] == false_name), None)
            if aid:
                h2 = list(hits) + [SymptomHit(atom_id=aid, name=false_name,
                                              source="text", confidence=0.85,
                                              match="llm")]
                c2 = VP.diagnose(h2, kb)
                t2 = c2[0] if c2 else None
                if t2 is not None and t2.syndrome_id == top.syndrome_id:
                    chk["s2_same"] += 1
                else:
                    chk["s2_chg"] += 1
        want = {v.strip().upper() for v in args.variants.split(",") if v.strip()}
        for variant, base in [(v, b) for v, b in (("P0", legacy), ("P1", p1))
                              if v in want]:
            conds = {"C": (base, None), "S1": inject_drop(base)}
            # 拿不到可注入的目标就不生成该条件，否则会退化成"未注入"、
            # 把 C 组样本混进 S2/S3 的统计里。
            if false_name:
                conds["S2"] = inject_false_positive(base, false_name)
            if adj is not None:
                conds["S3"] = inject_adjacent(base, adj)
            for cond, (user, target) in conds.items():
                jobs.append((variant, cond, user, target, ok))

    def work(job):
        variant, cond, user, target, ok = job
        return variant, cond, target, ok, call(user, cfg)

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(work, jobs))
    else:
        results = [work(j) for j in jobs]

    stat: dict[tuple[str, str, bool], dict] = {}
    for variant, cond, target, ok, d in results:
        s = stat.setdefault((variant, cond, ok),
                            {"valid": 0, "weak": 0, "invalid": 0,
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
    n2 = chk["s2_same"] + chk["s2_chg"]
    print("注入有效性：S1 同 top %d/%d（其中降档 %d）、top 变 %d；"
          "S2 证型不变 %d/%d"
          % (chk["s1_same"], chk["n"], chk["s1_drop"], chk["s1_chg"],
             chk["s2_same"], n2))
    for ok, label in ((True, "系统判对 —— 这里的 non-valid 才是真误杀"),
                      (False, "系统判错 —— 这里的 non-valid 是正确拦截")):
        if not any(k[2] == ok for k in stat):
            continue
        print()
        print("【%s】" % label)
        print("%-4s %-4s %7s %7s %8s %10s %10s %10s"
              % ("形态", "条件", "valid", "weak", "invalid", "non-valid",
                 "weakest命中", "weakest空"))
        for variant in ("P0", "P1"):
            for cond in ("C", "S1", "S2", "S3"):
                s = stat.get((variant, cond, ok))
                if not s:
                    continue
                n = s["n"] or 1
                hit = s["weakest_hit"] / s["target"] if s["target"] else 0.0
                print("%-4s %-4s %7.3f %7.3f %8.3f %10.3f %10.3f %10.3f"
                      % (variant, cond, s["valid"] / n, s["weak"] / n,
                         s["invalid"] / n, (s["weak"] + s["invalid"]) / n,
                         hit, s["weakest_empty"] / n)
                      + ("  解析失败 %d" % s["parse_fail"] if s["parse_fail"] else ""))
    print()
    for ok, label in ((True, "判对子集"), (False, "判错子集")):
        for variant in ("P0", "P1"):
            c = stat.get((variant, "C", ok))
            if not c:
                continue
            n = c["n"] or 1
            base_non = (c["weak"] + c["invalid"]) / n
            base_inv = c["invalid"] / n
            parts = []
            for cond in ("S1", "S2", "S3"):
                s = stat.get((variant, cond, ok))
                if not s:
                    continue
                m = s["n"] or 1
                parts.append("%s %+.3f/%+.3f"
                             % (cond,
                                (s["weak"] + s["invalid"]) / m - base_non,
                                s["invalid"] / m - base_inv))
            print("%s [%s] 检出净增益（non-valid/invalid）：%s"
                  % (variant, label, " | ".join(parts)))
    print()
    print("判据：只在「系统判对」子集上看误杀与检出；"
          "「系统判错」子集上的 non-valid 是模型正确发现系统错误。")


if __name__ == "__main__":
    main()
