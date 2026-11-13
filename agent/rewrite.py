"""用 LLM 改写文案的可改写段。

边界很硬：
- 只改写措辞，不产生新事实。
- 生活建议、就医提示、出处、免责声明在 compose 里原样拼接，模型碰不到。
- 改写后做四项校验，任一项不过即抛错，由 compose 退回模板。

校验思路：**允许集合从输入文本自身推导**。
输入里出现的药名/剂量是唯一合法集合，输出多一个都算幻觉。
"""

from __future__ import annotations

import re
from dataclasses import replace

from .llm import LLMConfig, LLMError, chat
from .store import Knowledge

DOSAGE_TOKEN = re.compile(r"\d+(?:\.\d+)?\s*(?:克|g|G|mg|毫克|毫升|ml|mL|钱|两|分|枚|片|粒|丸|袋|剂)")
# 患者端严禁出现剂量与疗程表述
CLINICAL_LEAK = re.compile(r"(每日\s*\d+\s*剂|疗程|遵医嘱|水煎|先煎|后下|包煎|冲服)")
FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$")

SYSTEM = """你是中医健康文案编辑。任务：把给定文本改写得更自然通顺，像医生在跟人说话。

硬性规则：
1. 只能使用原文已有的事实。不得新增或推断任何症状、证型、药名、剂量、证据等级、文献出处。
2. 不得删减专业结论：证型名、方剂名、药物名必须原样保留，一个都不能少。
3. 保留原有的【】小标题，不要新增小标题。
4. 不要添加免责声明、就医建议、生活建议——这些由外部拼接，你写了会重复。
5. 直接输出正文，不要解释你的改动，不要加代码块。"""

AUDIENCE_HINT = {
    "patient": "受众：普通患者。用大白话，少用术语；语气平和、不吓人。目标 200-400 字。",
    "clinician": "受众：中医师。保持专业与结构化，逐项保留判据明细、方剂组成、加减、用法、疗程与安全提示。",
}

# 医生端要保留的细节多，预算单独给
MAX_TOKENS = {"patient": 600, "clinician": 1600}


def _strip_fence(text: str) -> str:
    return FENCE.sub("", text.strip()).strip()


def _herb_names(text: str, kb: Knowledge) -> set[str]:
    return {name for name in kb.herb_index if name in text}


def _dosages(text: str) -> set[str]:
    return {m.group(0).replace(" ", "") for m in DOSAGE_TOKEN.finditer(text)}


def validate(original: str, rewritten: str, audience: str, kb: Knowledge) -> list[str]:
    """返回违规项；空列表表示通过。"""
    problems: list[str] = []
    out = rewritten.strip()

    if not out:
        return ["输出为空"]

    # 长度只做兜底：改写允许压缩措辞，但要防止截断或注水
    min_len = 40 if audience == "patient" else 80
    max_len = max(600, int(len(original) * 3) + 200)
    if len(out) < min_len:
        problems.append(f"输出过短（{len(out)} 字），疑似被截断")
    if len(out) > max_len:
        problems.append(f"输出过长（{len(out)} 字），超出原文 {len(original)} 字的合理范围")

    # 截断检测只对患者端有意义：医生端是结构化清单，末行常以数值结尾（如「疗程：4周」）
    if audience == "patient":
        terminators = ("。", "！", "？", "；", "】", "）", ")", '"', "'", "\n")
        if out and not out.endswith(terminators):
            problems.append(f"输出未正常结束（末字「{out[-1]}」），疑似被截断")

    # 1. 药名幻觉：输出中的药名必须是原文出现过的
    new_herbs = _herb_names(out, kb) - _herb_names(original, kb)
    if new_herbs:
        problems.append(f"新增了原文没有的药名：{'、'.join(sorted(new_herbs)[:6])}")

    # 2. 剂量幻觉：输出中的剂量必须是原文出现过的
    new_dosages = _dosages(out) - _dosages(original)
    if new_dosages:
        problems.append(f"新增了原文没有的剂量：{'、'.join(sorted(new_dosages)[:6])}")

    # 3. 患者端不得出现临床操作与疗程表述
    if audience == "patient":
        leak = CLINICAL_LEAK.findall(out)
        if leak:
            problems.append(f"患者端出现临床表述：{'、'.join(sorted(set(leak))[:5])}")
        if re.search(r"\d+\s*(?:克|g|毫升|ml)", out):
            problems.append("患者端出现剂量数字")

    # 4. 专业结论不得丢失：原文的方名与证型名必须保留
    if audience == "clinician":
        for name in re.findall(r"\d+\.\s*([^\s（(｜]+)", original):
            if name and name not in out:
                problems.append(f"丢失了方剂「{name}」")
        for syn in re.findall(r"【证型判定】([\s\S]{0,200})", original):
            for name in re.findall(r"·\s*(\S+证)", syn):
                if name not in out:
                    problems.append(f"丢失了证型「{name}」")

    return problems


def make_rewriter(
    kb: Knowledge,
    cfg: LLMConfig | None = None,
    chat_fn=chat,
):
    """构造符合 compose.Rewriter 签名的可调用对象。"""
    cfg = cfg or LLMConfig()

    def rewriter(text: str, audience: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{AUDIENCE_HINT[audience]}\n\n待改写文本：\n{text}"},
        ]
        raw = chat_fn(messages, replace(cfg, max_tokens=MAX_TOKENS[audience]))
        out = _strip_fence(raw)
        problems = validate(text, out, audience, kb)
        if problems:
            raise LLMError("改写未通过校验：" + "；".join(problems))
        return out

    return rewriter
