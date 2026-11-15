"""最终融合的 LLM 仲裁：审推理链、审方剂方向、写健康建议。

三层职责，只有两处 LLM 调用：

    judge()    判定：推理有效性 + 每首候选的方向（1 次调用）
    advise()   生成：证型相关的健康建议（1 次调用，失败回退模板）

为什么拆成两次：失败语义不同。判定失败要**保守**（不加任何新方、按原结论走），
生成失败可**回退**（用原来的 4 条模板条款）。混在一次调用里，"写文案"出错会
连带"能不能出方"一起失败。

本模块不做的事：不改证型（只提示）、不选方（只判定）、不碰安全校验
（`check_formula` 由 pipeline 照常执行）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .models import FormulaVerdict, ReasoningAudit
from .rerank import TREATMENT_VOCAB
from .store import Knowledge

VERDICTS = {"valid", "weak", "invalid"}
RELEVANCE = {"match", "opposite", "unrelated"}


@dataclass
class FusionOutcome:
    audit: ReasoningAudit
    verdicts: list[FormulaVerdict] = field(default_factory=list)


def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _treatment_actions(top, kb: Knowledge) -> list[str]:
    """该证型治法的动作词（原短语 + 拆分后的动作词）。

    原短语保留是必要的：模型常直接引用「温中散寒」整词，而不是拆出来的「温中」。
    """
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not syn:
        return []
    out: list[str] = []
    for phrase in re.split(r"[，、；]", syn["treatment_principle"]):
        phrase = phrase.strip()
        if len(phrase) >= 2:
            out.append(phrase)
            out.extend(w for w in TREATMENT_VOCAB if w in phrase)
    seen: set[str] = set()
    return [t for t in out if not (t in seen or seen.add(t))]


def validate_judge(raw, candidates: list[dict], top, kb: Knowledge,
                   atom_names: set[str]) -> FusionOutcome | None:
    """五道校验。结构性错误返回 None（调用方按"判定失败"保守处理）。

      1 verdict 在三值闭集内
      2 weakest 必须是本次已识别原子之一
      3 i 在候选编号范围内
      4 basis 必须是治法动作词 或 该方功效段原文子串，否则降 unrelated
      5 hint 在证型闭集内

    第 4 道是核心：它把"依据"变成二选一的可验证对象 —— 要么指向证型治法
    （方向一致），要么指向功效段原文（确实从文本里读出来的）。两者都不占，
    说明依据是编的。
    """
    if not isinstance(raw, dict):
        return None
    reasoning = raw.get("reasoning") or {}
    verdict = str(reasoning.get("verdict", "")).strip()
    if verdict not in VERDICTS:
        return None

    weakest = str(reasoning.get("weakest", "") or "").strip()
    if weakest not in atom_names:
        weakest = ""
    audit = ReasoningAudit(verdict=verdict, weakest=weakest,
                           note=str(reasoning.get("note", "") or "")[:40])

    actions = _treatment_actions(top, kb)
    syndrome_ids = {s["id"] for s in kb.syndromes["syndromes"]}
    verdicts: list[FormulaVerdict] = []
    for item in raw.get("formulas") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("i", 0))
        except (TypeError, ValueError):
            continue
        if not (1 <= idx <= len(candidates)):
            continue
        cand = candidates[idx - 1]
        relevance = str(item.get("relevance", "")).strip()
        if relevance not in RELEVANCE:
            continue
        basis = str(item.get("basis", "") or "").strip()
        if relevance != "unrelated":
            ok = bool(basis) and (
                any(a in basis for a in actions)
                or basis in (cand.get("function") or "")
            )
            if not ok:
                relevance = "unrelated"
        hint = str(item.get("hint", "") or "").strip()
        if hint not in syndrome_ids:
            hint = ""
        verdicts.append(FormulaVerdict(name=cand.get("name", ""), relevance=relevance,
                                       basis=basis, syndrome_hint=hint))
    return FusionOutcome(audit=audit, verdicts=verdicts)
