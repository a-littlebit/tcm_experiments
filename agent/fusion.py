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
from dataclasses import dataclass, field, replace

from .llm import LLMConfig, LLMError, chat
from .models import FormulaVerdict, HealthAdvice, ReasoningAudit
from .rerank import TREATMENT_VOCAB
from .store import Knowledge

VERDICTS = {"valid", "weak", "invalid"}
RELEVANCE = {"strong_match", "match", "opposite", "unrelated"}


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
        from_treatment = any(a in basis for a in actions) if basis else False
        from_function = bool(basis) and basis in (cand.get("function") or "")
        if relevance == "strong_match":
            # 最高档必须给出具体证据：basis 得引用功效段原文，不能只写治法词。
            # 模型常用「……」把几段原文串起来（如「治脾胃虚寒证……呕吐腹痛」），
            # 所以按标点拆片后逐段核对，至少两段命中才算"具体对应"。
            fn = cand.get("function") or ""
            parts = [p.strip() for p in
                     re.split(r"[…。、，,；;]+", basis) if len(p.strip()) >= 2]
            from_function = len(parts) >= 2 and sum(1 for p in parts if p in fn) >= 2
            if not from_function:
                relevance = "match"
        elif relevance != "unrelated":
            ok = bool(basis) and (from_treatment or from_function)
            if not ok:
                relevance = "unrelated"
        hint = str(item.get("hint", "") or "").strip()
        if hint not in syndrome_ids:
            hint = ""
        verdicts.append(FormulaVerdict(name=cand.get("name", ""), relevance=relevance,
                                       basis=basis, basis_from_treatment=from_treatment,
                                       syndrome_hint=hint))
    return FusionOutcome(audit=audit, verdicts=verdicts)


_JUDGE_SYSTEM = """你是中医脾胃病门诊的复核医师。系统已经给出一个结论：一个候选证型，
以及它对证据的把握档位——confirmed（认为证据已满足）、suspected（认为证据不全）、
excluded（认为不符合）。

你的任务是**审计这个结论**：判断「患者原话」与「系统给出的这个结论（证型 + 档位）」
是否相符。

关键：比较对象是「患者原话」与「系统的结论」，不是「患者原话」与「这个证型本身」。
同一个证型，档位不同，结论就可能对也可能是错的。判断时务必把档位一起看。

一、复核系统结论。先把原话的支持程度与系统档位对上：
   原话"典型表现基本都在" ≈ confirmed；"方向对但关键表现缺失" ≈ suspected；
   "几乎找不到该证型的表现" ≈ excluded。

   - valid：两者相符。包含：
       · 原话支持 confirmed，系统给 confirmed；
       · 原话只有 suspected 量级，系统给 suspected；
       · 原话证据不足（无论方向对不对），系统给 excluded。
   - weak：差一档。例如：
       · 原话支持 confirmed，系统只给 suspected；
       · 原话只有 suspected 量级，系统却给 confirmed。
   - invalid：差两档，或方向相反。例如：
       · 原话与该证型典型表现高度吻合，系统却给 excluded；
       · 原话几乎找不到该证型的表现，系统却给 confirmed；
       · 系统判的方向与原话相反（判为虚寒，原话却只有热象）。

   weakest 是**可选项**：只有在你确实发现某条识别结果可疑
   （与患者原话不符，或它成立与否会直接翻转结论）时才填写，
   只能从已识别症状里选，不要编造。
   证据链完整、没有可疑项时务必留空字符串，不要为了填满字段随便挑一条。

二、判断每首候选方与本证型的方向，分四档（由高到低）：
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
   （形如 S-05），没有就留空。

只输出 JSON，不要解释、不要代码块围栏：
{"reasoning":{"verdict":"valid|weak|invalid","weakest":"","note":"不超过30字"},
 "formulas":[{"i":1,"relevance":"match","basis":"温中散寒","hint":""}]}"""


# P1 审计说明（规格 §20）。这一句是整条链路的关键：
# 把"上游识别结果"从既定事实降级为待审计材料，避免模型顺着系统结论复述。
# 实测干净样本误杀从 0.950 降到 0.700，同时 invalid 检出率不变（0.800）。
# 这段文本同时被 eval/verdict_probe.py 复用，不要在两处各写一份。
AUDIT_NOTICE = (
    "【审计要求】下方的证型判定、判据标记与症状识别结果均来自上游自动流程，"
    "可能存在错误，是待你审计的材料，不是既定事实。"
    "请回到患者原话独立核对：若识别结果与原文不符、或证据不足以支撑该证型，"
    "应如实判为 weak 或 invalid，不要顺着已给出的结论复述。\n"
)


def _judge_prompt(text: str, hits, top, candidates: list[dict], kb: Knowledge) -> str:
    """把「原文 + 待审计材料 + 候选方」排成一张可读的表（P1 形态）。

    两处刻意的删减（规格 §20 实测依据）：

    - **不标 ✓/✗**：实测把全部 ✓ 改成 ✗ 时 verdict 纹丝不动，说明模型不看
      判据满足标记；保留它反而给上游结论一种"已被核实"的权威感。
    - **不标 (llm)/(exact) 等来源**：来源标签不参与判断，同样只增加权威感。

    判据条目本身保留，让模型知道这个证型该有哪些表现，由它回到原话核对。
    AUDIT_NOTICE 放在最前面，明确这些材料可能有错。
    """
    names = "、".join(getattr(h, "name", h) for h in hits) or "（无）"
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    lines = [f"患者原话：{text}",
             f"已识别症状：{names}",
             f"当前证型：{getattr(top, 'name', '')}（{getattr(top, 'tier', '')}）"]
    if syn:
        for kind, label in (("primary", "主症"), ("secondary", "次症")):
            items = syn.get(kind) or []
            if not items:
                continue
            lines.append(f"  {label}：" + " ".join(
                item.get("text", "") for item in items))
        tongue = (syn.get("tongue") or {}).get("raw", "")
        pulse = (syn.get("pulse") or {}).get("raw", "")
        if tongue or pulse:
            lines.append(f"  舌脉：{tongue} {pulse}"
                         f"（符合度 {getattr(top, 't_ratio', 0.0):.2f}）")
        lines.append(f"治法：{syn['treatment_principle']}")
    lines.append("")
    lines.append(f"候选方（{len(candidates)} 首）：")
    for i, c in enumerate(candidates, 1):
        lines.append(f"[{i}] {c['name']} | {c.get('function', '')}")
    return AUDIT_NOTICE + "\n".join(lines)


def judge(text: str, hits, top, candidates: list[dict], kb: Knowledge,
          cfg=None) -> FusionOutcome | None:
    """一次判定调用。无 key / 超时 / 格式坏一律返回 None，不抛。"""
    if not text or not candidates:
        return None
    cfg = cfg or LLMConfig(temperature=0.0)
    if not cfg.available():
        return None
    msgs = [{"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _judge_prompt(text, hits, top, candidates, kb)}]
    try:
        raw = chat(msgs, cfg)
    except (LLMError, OSError, TimeoutError):
        return None
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, TypeError):
        return None
    atom_names = {getattr(h, "name", h) for h in hits}
    return validate_judge(data, candidates, top, kb, atom_names)


def adjudicate_hint(v: FormulaVerdict, hits, kb: Knowledge) -> FormulaVerdict:
    """提名裁定：用**现有 atoms** 重跑 diagnose，LLM 自己说的话不算数。

    达 suspected/confirmed 才保留，否则清空 —— 宁可漏一个真方向，
    也不凭空多一个假结论。
    """
    if not v.syndrome_hint:
        return v
    if not hits:
        return replace(v, syndrome_hint="", syndrome_hint_tier="")
    from .diagnose import diagnose  # noqa: PLC0415  避免循环导入

    tier = ""
    for c in diagnose(hits, kb):
        if c.syndrome_id == v.syndrome_hint:
            tier = c.tier
            break
    if tier in ("confirmed", "suspected"):
        return replace(v, syndrome_hint_tier=tier)
    return replace(v, syndrome_hint="", syndrome_hint_tier="")


_ADVISE_SYSTEM = """你是中医脾胃病门诊的健康宣教员。根据给出的证型与治法，写 3–5 条
饮食起居建议。硬性要求：

1. 每条必须标注 basis：从「治法」里原样挑一个词填写，表示这条建议服务于哪个治法。
2. 只谈饮食、起居、作息、情绪、运动，不得出现任何中药名、中成药名、剂量。
3. 每条 10–60 字，具体可执行，不要写"注意饮食"这类空话。
4. 不说"可以治愈""一定有效"，不用证型名以外的诊断术语。
5. 不要出现与治法方向相反的建议（如治法为温中散寒时，不要建议清热、吃寒凉之物）。
6. 若给出「患者情况」，必须据此调整，不能照抄通用建议：
   妊娠/哺乳期避开活血、峻下、大温大补与长时间禁食；老年人避免剧烈运动、
   过度节食与骤然改变作息；糖尿病者限制高糖水果与精制主食；有基础病时选更保守的选项。
   与人群冲突的那一条要直接换掉，而不是加一句"酌情"。

只输出 JSON 数组，不要解释、不要代码块围栏：
[{"text":"少吃生冷，水果放常温再吃","basis":"温中散寒"}]"""

ADVICE_MIN, ADVICE_MAX = 3, 5
ADVICE_LEN = (10, 60)


def validate_advice(raw, top, kb: Knowledge) -> list:
    """三道校验：治法锚定 / 不含药名 / 条数与长度。

    药名检查会连带拦掉「生姜、大枣、山药」这类药食同源词 —— 有意为之。
    不为它们开白名单：白名单本身会变成新的知识散落处，而"建议里别出现药"
    这条红线比"少说一句姜茶"重要。
    """
    if not isinstance(raw, list):
        return []
    actions = _treatment_actions(top, kb)
    # 单字药名（如「桂」）做子串匹配会大面积误伤，只用两字以上的
    herbs = [h for h in kb.herb_index if len(h) >= 2]
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "") or "").strip()
        basis = str(item.get("basis", "") or "").strip()
        if not (ADVICE_LEN[0] <= len(text) <= ADVICE_LEN[1]):
            continue
        if not any(a in basis for a in actions):
            continue
        if any(h in text for h in herbs):
            continue
        out.append(HealthAdvice(text=text, basis=basis))
        if len(out) >= ADVICE_MAX:
            break
    return out if len(out) >= ADVICE_MIN else []


def profile_line(profile) -> str:
    """把 PatientProfile 渲染成一行人群特征。无信息时返回空串。"""
    if profile is None:
        return ""
    parts: list[str] = []
    age = getattr(profile, "age", None)
    if age:
        parts.append(f"{age} 岁")
    sex = getattr(profile, "sex", "unknown")
    if sex in ("male", "female"):
        parts.append("男性" if sex == "male" else "女性")
    if getattr(profile, "pregnant", False):
        parts.append("妊娠期")
    if getattr(profile, "lactating", False):
        parts.append("哺乳期")
    if getattr(profile, "menstruating", False):
        parts.append("月经期")
    conds = list(getattr(profile, "conditions", None) or [])
    if conds:
        parts.append("基础病：" + "、".join(conds))
    return "；".join(parts)


def advise(top, hits, kb: Knowledge, cfg=None, profile=None) -> list:
    """生成健康建议。任何失败返回空列表，调用方回退到模板条款。

    `profile` 只影响措辞（妊娠/哺乳/高龄/基础病），**不放宽安全校验**：
    人群禁忌靠提示词约束，药名与治法锚定的硬校验一条不少。
    """
    if not cfg:
        cfg = LLMConfig(temperature=0.4)
    if not cfg.available() or top is None:
        return []
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    if not syn:
        return []
    symptoms = "、".join(getattr(h, "name", str(h)) for h in hits[:6]) or "（未记录）"
    people = profile_line(profile) or "未提供"
    user = (f"证型：{syn['name']}\n治法：{syn['treatment_principle']}\n"
            f"主要症状：{symptoms}\n患者情况：{people}\n\n只输出 JSON 数组。")
    try:
        raw = chat([{"role": "system", "content": _ADVISE_SYSTEM},
                    {"role": "user", "content": user}], cfg)
    except (LLMError, OSError, TimeoutError):
        return []
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, TypeError):
        return []
    return validate_advice(data, top, kb)
