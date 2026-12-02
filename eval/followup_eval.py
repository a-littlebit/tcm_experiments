"""追问策略效率实验：达到唯一 confirmed 需要几轮、共问几项。

构造：从目标证型的完整判据原子出发（此时 confirmed），抽掉 1–2 个原子使其掉到
suspected，再从同病种相邻证型掺 2 个原子制造其他 suspect。要求初始 0 个 confirmed、
目标仍在最小 need 集合内。

oracle：问到的判据项属于目标证型就答「是」并补上对应原子，否则答「否」。
因此每个 case 的追问路径完全由策略决定，与被试模型无关。

对照：
- ``shared``：旧策略（top3 共享缺失项），来源 commit ``00efe50``；
- ``need-k``：现行策略，每轮最多 k 项，来源 commit ``4a47523``。

指标：收敛率、平均轮次、每轮项数、总项数、复合率、追错率。
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from agent.diagnose import diagnose  # noqa: E402
from agent.models import SymptomHit  # noqa: E402
from agent.store import load_knowledge  # noqa: E402
from vendor import followup_need, followup_shared  # noqa: E402

TIER_RANK = {"confirmed": 0, "suspected": 1, "excluded": 2}
MAX_ROUNDS = 12


@dataclass
class RC:
    syndrome_id: str
    name: str
    tier: str
    score: float
    m: int
    s: int
    need: int | None
    min_primary: int
    min_secondary: int
    evidence: list
    gate_relaxed: bool = False
    order: int = 0


@dataclass
class Case:
    case_id: str
    target: str
    target_name: str
    atoms: list[str]
    need: int
    suspects: list[str] = field(default_factory=list)


def _refs(kb, item: dict) -> list[str]:
    out: list[str] = []
    for ref in item.get("alternatives") or []:
        if "atom" in ref:
            out.append(ref["atom"])
        else:
            out.extend(kb.groups[ref["group"]]["atoms"])
    return [a for a in out if a in kb.symptoms]


def _judgeable(kb, syn: dict) -> tuple[int, int]:
    p = sum(1 for it in syn.get("primary") or [] if _refs(kb, it))
    s = sum(1 for it in syn.get("secondary") or [] if _refs(kb, it))
    return p, s


def _need(cand, syn: dict, judgeable: dict[str, tuple[int, int]]) -> int | None:
    gate = syn.get("gate") or {}
    mp = gate.get("min_primary", 2)
    ms = gate.get("min_secondary", 2)
    jp, js = judgeable[syn["id"]]
    if jp < mp or js < ms:
        return None
    return max(0, mp - cand.m) + max(0, ms - cand.s)


def _diagnose(kb, active: set[str], syns: dict, judgeable) -> list[RC]:
    hits = [
        SymptomHit(atom_id=a, name=kb.symptoms[a]["name"], source="text")
        for a in sorted(active)
        if a in kb.symptoms
    ]
    raw = diagnose(hits, kb)
    out: list[RC] = []
    for idx, cand in enumerate(raw):
        syn = syns[cand.syndrome_id]
        gate = syn.get("gate") or {}
        out.append(RC(
            syndrome_id=cand.syndrome_id,
            name=cand.name,
            tier=cand.tier,
            score=cand.score,
            m=cand.m,
            s=cand.s,
            need=_need(cand, syn, judgeable),
            min_primary=gate.get("min_primary", 2),
            min_secondary=gate.get("min_secondary", 2),
            evidence=cand.evidence,
            gate_relaxed=getattr(cand, "gate_relaxed", False),
            order=idx,
        ))
    return out


def _targets(cands: list[RC]) -> list[RC]:
    pool = [c for c in cands if c.tier != "excluded" and c.need is not None]
    if not pool:
        pool = [c for c in cands if c.m + c.s >= 1 and c.need is not None]
    if not pool:
        return []
    least = min(c.need for c in pool)
    return [c for c in pool if c.need == least]


def _coverage(cands: list[RC]) -> dict[str, int]:
    cov: dict[str, int] = {}
    for cand in cands:
        seen = set()
        for item in cand.evidence:
            for atom in item.matched_atoms:
                if atom not in seen:
                    seen.add(atom)
                    cov[atom] = cov.get(atom, 0) + 1
    return cov


def _diseases(syn: dict) -> set[str]:
    out: set[str] = set()
    for d in syn.get("diseases") or []:
        out.add(d["name"] if isinstance(d, dict) else str(d))
    return out


def build_cases(kb) -> tuple[list[Case], dict]:
    syns = {s["id"]: s for s in kb.syndromes["syndromes"]}
    judgeable = {sid: _judgeable(kb, s) for sid, s in syns.items()}
    cases: list[Case] = []
    skipped: list[str] = []

    for sid, syn in syns.items():
        gate = syn.get("gate") or {}
        mp = gate.get("min_primary", 2)
        ms = gate.get("min_secondary", 2)
        prim = [r for r in (_refs(kb, it) for it in syn.get("primary") or []) if r]
        sec = [r for r in (_refs(kb, it) for it in syn.get("secondary") or []) if r]
        if len(prim) < mp or len(sec) < ms:
            continue

        all_target: set[str] = set()
        for refs in prim + sec:
            all_target.update(refs)

        # need=1：缺一项；need=2：只满足单侧门槛（另一侧为 0）。
        variants = [
            ("s_gap", prim[:mp] + sec[: max(0, ms - 1)], 1),
            ("p_gap", prim[: max(0, mp - 1)] + sec[:ms], 1),
            ("p_only", prim[:mp], 2),
            ("s_only", sec[:ms], 2),
        ]

        for name, chosen, want_need in variants:
            if not chosen:
                continue
            atoms = list(dict.fromkeys(refs[0] for refs in chosen))
            cands = _diagnose(kb, set(atoms), syns, judgeable)
            me = next((c for c in cands if c.syndrome_id == sid), None)
            if me is None or me.tier != "suspected" or me.need != want_need:
                skipped.append(f"{sid}/{name}: 目标未到 suspected need={want_need}")
                continue
            if any(c.tier == "confirmed" for c in cands):
                skipped.append(f"{sid}/{name}: 仍有其它 confirmed")
                continue
            if me.syndrome_id not in {c.syndrome_id for c in _targets(cands)}:
                skipped.append(f"{sid}/{name}: 目标不在最小 need 集合")
                continue

            neighbors = [
                s for s in syns.values()
                if s["id"] != sid and (_diseases(s) & _diseases(syn))
            ]
            if not neighbors:
                neighbors = [s for s in syns.values() if s["id"] != sid]

            made = None
            for nb in neighbors:
                sec_atoms = list(dict.fromkeys(
                    a for it in nb.get("secondary") or [] for a in _refs(kb, it)
                ))
                pri_atoms = list(dict.fromkeys(
                    a for it in nb.get("primary") or [] for a in _refs(kb, it)
                ))
                pairs = list(itertools.combinations(sec_atoms, 2))
                pairs += list(itertools.combinations(pri_atoms, 2))
                for pair in pairs:
                    extra = [a for a in pair if a not in all_target]
                    if len(extra) < 2:
                        continue
                    trial = list(dict.fromkeys(atoms + extra))
                    tc = _diagnose(kb, set(trial), syns, judgeable)
                    tme = next((c for c in tc if c.syndrome_id == sid), None)
                    if tme is None or (tme.m, tme.s) != (me.m, me.s):
                        continue
                    if any(c.tier == "confirmed" for c in tc):
                        continue
                    suspects = [c.syndrome_id for c in tc if c.tier == "suspected"]
                    if len(suspects) < 2:
                        continue
                    if tme.syndrome_id not in {c.syndrome_id for c in _targets(tc)}:
                        continue

                    # 关键约束：把目标证型的全部判据补齐后，指南判定必须「只有它一个
                    # confirmed」。否则这条 case 在指南层面本来就是多证，用单标签判
                    # 对错就变成了超出指南的构造，不能算策略失败。
                    full = list(dict.fromkeys(sorted(all_target) + extra))
                    fc = _diagnose(kb, set(full), syns, judgeable)
                    fconf = [c for c in fc if c.tier == "confirmed"]
                    if len(fconf) != 1 or fconf[0].syndrome_id != sid:
                        skipped.append(f"{sid}/{name}/{nb['id']}: 补齐后是指南多证")
                        continue
                    made = Case(
                        case_id=f"{sid}-{name}-{nb['id']}",
                        target=sid,
                        target_name=syn["name"],
                        atoms=trial,
                        need=tme.need or 0,
                        suspects=suspects,
                    )
                    break
                if made is not None:
                    break
            if made is None:
                skipped.append(f"{sid}/{name}: 找不到能造出 >=2 suspect 的邻居")
            else:
                cases.append(made)

    stats = {
        "cases": len(cases),
        "by_need": {
            str(n): sum(1 for c in cases if c.need == n)
            for n in sorted({c.need for c in cases})
        },
        "skipped": len(skipped),
        "skipped_examples": skipped[:10],
    }
    return cases, stats


def _oracle_atom(kb, target: dict, text: str, active: set[str]) -> str | None:
    for it in (target.get("primary") or []) + (target.get("secondary") or []):
        if (it.get("text") or "").strip() != text:
            continue
        for atom in _refs(kb, it):
            if atom not in active:
                return atom
    return None


def simulate(kb, case: Case, syns, judgeable, policy, limit: int) -> dict:
    target = syns[case.target]
    active = set(case.atoms)
    asked: set[str] = set()
    rounds = 0
    per_round: list[int] = []
    total_items = 0

    for _ in range(MAX_ROUNDS):
        cands = _diagnose(kb, active, syns, judgeable)
        confirmed = [c for c in cands if c.tier == "confirmed"]
        if len(confirmed) == 1:
            ok = confirmed[0].syndrome_id == case.target
            return _result("success" if ok else "wrong", rounds, per_round, total_items)
        if len(confirmed) >= 2:
            return _result("composite", rounds, per_round, total_items)

        targets = _targets(cands)
        if not targets:
            return _result("no_target", rounds, per_round, total_items)
        questions = policy(cands, targets, limit, asked, _coverage(targets), rounds)
        questions = [q for q in questions if q not in asked]
        if not questions:
            return _result("no_question", rounds, per_round, total_items)

        rounds += 1
        per_round.append(len(questions))
        for text in questions:
            asked.add(text)
            atom = _oracle_atom(kb, target, text, active)
            total_items += 1
            if atom:
                active.add(atom)
    return _result("timeout", rounds, per_round, total_items)


def _result(status: str, rounds: int, per_round: list[int], total: int) -> dict:
    return {
        "status": status,
        "rounds": rounds,
        "items_per_round": per_round,
        "total_items": total,
    }


def _policy_shared(cands, targets, limit, asked, cov, offset=0):
    pool = [c for c in cands if c.tier != "excluded"]
    pool.sort(key=lambda c: c.order)
    return followup_shared.questions_for(pool, limit=limit, asked=asked)


def _policy_greedy(cands, targets, limit, asked, cov, offset=0):
    """负面对照：把所有目标的缺口一次问完。"""
    out: list[str] = []
    for cand in targets:
        for item in cand.evidence:
            if item.satisfied or item.kind not in ("primary", "secondary"):
                continue
            text = (item.text or "").strip()
            if not text or not item.matched_atoms or text in asked:
                continue
            if text not in out:
                out.append(text)
    return out


def _policy_need(cands, targets, limit, asked, cov, offset=0):
    # limit 小于目标数时轮转起点，避免永远只问 syndrome_id 最小的那个。
    if targets and offset:
        k = offset % len(targets)
        targets = targets[k:] + targets[:k]
    return followup_need.questions_for(
        targets, limit=limit, asked=asked, coverage=cov
    )


def summarize(rows: list[dict], cases: list[Case]) -> dict:
    n = len(cases)
    stats = {k: sum(1 for r in rows if r["result"]["status"] == k)
             for k in ("success", "composite", "wrong", "no_target", "no_question",
                       "no_progress", "timeout")}
    ok = [r for r in rows if r["result"]["status"] == "success"]
    rounds = [r["result"]["rounds"] for r in ok]
    per_round = [x for r in ok for x in r["result"]["items_per_round"]]
    total = [r["result"]["total_items"] for r in ok]
    return {
        "cases": n,
        **stats,
        "success_rate": round(len(ok) / n, 4) if n else 0.0,
        "avg_rounds": round(statistics.mean(rounds), 2) if rounds else None,
        "avg_items_per_round": round(statistics.mean(per_round), 2) if per_round else None,
        "avg_total_items": round(statistics.mean(total), 2) if total else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "followup_eval_result.json")
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    kb = load_knowledge()
    syns = {s["id"]: s for s in kb.syndromes["syndromes"]}
    judgeable = {sid: _judgeable(kb, s) for sid, s in syns.items()}

    cases, cstats = build_cases(kb)
    print(f"构造 {cstats['cases']} 例；need 分布 {cstats['by_need']}；跳过 {cstats['skipped']}")
    for line in cstats["skipped_examples"]:
        print("  skip:", line)

    policies = [("shared", 5, _policy_shared)]
    policies += [(f"need-{k}", k, _policy_need) for k in args.ks]
    policies += [("need-all", 99, _policy_need), ("greedy", 99, _policy_greedy)]

    results = []
    for name, limit, fn in policies:
        rows = []
        for case in cases:
            res = simulate(kb, case, syns, judgeable, fn, limit)
            rows.append({"case": case.case_id, "target": case.target,
                         "need": case.need, "result": res})
        summary = summarize(rows, cases)
        summary["policy"] = name
        summary["limit"] = limit
        results.append({"summary": summary, "rows": rows})
        s = summary
        print(f"{name:<10} limit={limit:<3} 收敛 {s['success_rate']:.1%}  "
              f"轮次 {s['avg_rounds']}  每轮 {s['avg_items_per_round']}  "
              f"总项 {s['avg_total_items']}  复合 {s['composite']}  错 {s['wrong']}  "
              f"无题 {s['no_question']}  超时 {s['timeout']}")

    # 按 need 分层看 need-all，确认「缺口越大越慢」是否符合预期
    by_need = {}
    for block in results:
        if block["summary"]["policy"] != "need-all":
            continue
        for n in sorted({c.need for c in cases}):
            rows = [r for r in block["rows"] if r["need"] == n]
            if rows:
                by_need[str(n)] = summarize(rows, [c for c in cases if c.need == n])

    payload = {
        "cases": cstats,
        "policies": [b["summary"] for b in results],
        "by_need_need_all": by_need,
        "detail": {b["summary"]["policy"]: b["rows"] for b in results},
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
