"""need 追问策略快照：只问 need 最小的目标，多目标取特异原子集。

来源：`tcm_inference_backend` commit `4a47523` 的
`src/tcm_inference/steps/followup.py`。只去掉正式项目的领域对象依赖，改为鸭子类型；
缺口拆分、特异集、稀有度回退的规则逐字保留。

同步条件：正式项目再改追问策略时，本文件不动——它代表本次实验的被测实现。
"""

from __future__ import annotations

FALLBACK_QUESTIONS = (
    "胃脘部是否胀闷或疼痛",
    "食欲与大便情况",
    "是否怕凉、口干口苦",
)


def _eligible(item, asked: set[str], denied: set[str]) -> bool:
    if item.satisfied or item.kind not in ("primary", "secondary"):
        return False
    text = (item.text or "").strip()
    if not text or not item.matched_atoms:
        return False
    if text in asked:
        return False
    if all(atom in denied for atom in item.matched_atoms):
        return False
    return True


def _missing_items(cand, asked: set[str], denied: set[str]) -> list:
    return [e for e in cand.evidence if _eligible(e, asked, denied)]


def _gap_items(cand, items: list) -> list:
    lack_p = max(0, cand.min_primary - cand.m)
    lack_s = max(0, cand.min_secondary - cand.s)
    primary = [e for e in items if e.kind == "primary"][:lack_p]
    secondary = [e for e in items if e.kind == "secondary"][:lack_s]
    return primary + secondary


def _spec_items(items: list, other_atoms: set[str]) -> list:
    return [e for e in items if set(e.matched_atoms) - other_atoms]


def _rarest(items: list, coverage: dict[str, int]) -> str | None:
    best = None
    for item in items:
        text = (item.text or "").strip()
        if not text:
            continue
        for atom in item.matched_atoms:
            key = (coverage.get(atom, 1 << 30), atom)
            if best is None or key < best[0]:
                best = (key, text)
    return best[1] if best is not None else None


def questions_for(
    targets,
    limit: int = 5,
    asked: set[str] | None = None,
    denied: set[str] | None = None,
    coverage: dict[str, int] | None = None,
) -> list[str]:
    """`targets` 必须已经是「need 相同且最小」的那批候选。"""
    asked = asked or set()
    denied = denied or set()
    targets = list(targets)
    if not targets:
        return []

    if len(targets) == 1:
        items = _gap_items(targets[0], _missing_items(targets[0], asked, denied))
        return [e.text for e in items][:limit]

    per_target = {c.syndrome_id: _missing_items(c, asked, denied) for c in targets}
    specs: list[list] = []
    for cand in targets:
        others: set[str] = set()
        for sid, items in per_target.items():
            if sid == cand.syndrome_id:
                continue
            for item in items:
                others.update(item.matched_atoms)
        specs.append(_spec_items(per_target[cand.syndrome_id], others))

    questions: list[str] = []
    if any(specs):
        depth = 0
        while len(questions) < limit and any(depth < len(s) for s in specs):
            for spec in specs:
                if depth < len(spec) and len(questions) < limit:
                    text = (spec[depth].text or "").strip()
                    if text and text not in questions:
                        questions.append(text)
            depth += 1
        return questions

    pool = [item for items in per_target.values() for item in items]
    rarest = _rarest(pool, coverage or {})
    return [rarest] if rarest else []
