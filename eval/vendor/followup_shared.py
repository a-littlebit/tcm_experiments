"""旧追问策略快照：top3 候选的「共享缺失项」优先。

来源：`tcm_inference_backend` commit `00efe50`（按 need 排序改造之前）的
`src/tcm_inference/steps/followup.py::_questions_from_candidates`。
只做两处适配：去掉正式项目的领域对象依赖，改为鸭子类型；其余排序键逐字保留。

同步条件：正式项目再改追问策略时，本文件不动——它代表「改造前的对照」。
"""

from __future__ import annotations

FALLBACK_QUESTIONS = (
    "胃脘部是否胀闷或疼痛",
    "食欲与大便情况",
    "是否怕凉、口干口苦",
)


def questions_for(
    candidates,
    limit: int = 5,
    asked: set[str] | None = None,
    denied: set[str] | None = None,
) -> list[str]:
    asked = asked or set()
    denied = denied or set()
    pool = list(candidates)
    normal = [c for c in pool if not getattr(c, "gate_relaxed", False)] or pool
    ranked = normal[:3]

    stats: dict[str, dict] = {}
    for i, cand in enumerate(ranked):
        for e in cand.evidence:
            if e.satisfied or e.kind not in ("primary", "secondary"):
                continue
            text = (e.text or "").strip()
            if not text or not e.matched_atoms:
                continue
            if all(a in denied for a in e.matched_atoms):
                continue
            if text in asked:
                continue
            st = stats.setdefault(text, {"shared": 0, "primary": 0, "rank": i})
            st["shared"] += 1
            if e.kind == "primary":
                st["primary"] += 1
            st["rank"] = min(st["rank"], i)

    if not stats:
        return [q for q in FALLBACK_QUESTIONS if q not in asked][:limit]

    order = sorted(
        stats.items(),
        key=lambda kv: (
            -kv[1]["shared"],
            -kv[1]["primary"],
            kv[1]["rank"],
            len(kv[0]),
            kv[0],
        ),
    )
    return [text for text, _ in order[:limit]]
