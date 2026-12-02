"""need 追问策略快照：只问 need 最小的目标，多目标取特异原子集。

来源：`tcm_inference_backend` commit `78e5d3b` 的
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


def _eligible(item, asked: set[str], unavailable: set[str]) -> bool:
    if item.satisfied or item.kind not in ("primary", "secondary"):
        return False
    text = (item.text or "").strip()
    if not text or not item.matched_atoms:
        return False
    if text in asked:
        return False
    if all(atom in unavailable for atom in item.matched_atoms):
        return False
    return True


def _missing_items(cand, asked: set[str], unavailable: set[str]) -> list:
    return [e for e in cand.evidence if _eligible(e, asked, unavailable)]


def _gap_items(cand, items: list) -> list:
    lack_p = max(0, cand.min_primary - cand.m)
    lack_s = max(0, cand.min_secondary - cand.s)
    primary = [e for e in items if e.kind == "primary"][:lack_p]
    secondary = [e for e in items if e.kind == "secondary"][:lack_s]
    return primary + secondary


def _item_key(item, coverage: dict[str, int]):
    return min((coverage.get(a, 1 << 30), a) for a in item.matched_atoms)


def _multi_target(per_target: dict[str, list], coverage: dict[str, int], limit: int) -> list[str]:
    # 每个目标按「原子在目标集内的稀缺度」排序后轮转；覆盖度 1 即特异项。
    ranked = [
        sorted(items, key=lambda e: _item_key(e, coverage))
        for items in per_target.values()
    ]
    out: list[str] = []
    # 每轮每个目标只问 1 项：多问共享项不会加快收敛，反而把别的证型推过门槛。
    for items in ranked:
        if len(out) >= limit:
            break
        if not items:
            continue
        text = (items[0].text or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def questions_for(
    targets,
    limit: int = 5,
    asked: set[str] | None = None,
    unavailable: set[str] | None = None,
    coverage: dict[str, int] | None = None,
) -> list[str]:
    """`targets` 必须已经是「need 相同且最小」的那批候选。"""
    asked = asked or set()
    unavailable = unavailable or set()
    targets = list(targets)
    if not targets:
        return []

    if len(targets) == 1:
        items = _gap_items(targets[0], _missing_items(targets[0], asked, unavailable))
        return [e.text for e in items][:limit]

    per_target = {
        c.syndrome_id: _missing_items(c, asked, unavailable) for c in targets
    }
    return _multi_target(per_target, coverage or {}, limit)
