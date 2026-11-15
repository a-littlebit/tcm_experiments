"""LLM 仲裁层：把词法层没解释的分句交给 LLM，在 95 原子闭集内判定。

为什么需要它
------------
独立评测集（`eval/atom_extracting`，另一模型生成、另一 Agent 盲标）上，
纯词法的原子 recall 只有 0.49：患者说「吃完就鼓包」「胸口火辣辣」「嗓子像卡东西」，
词表里都没有，字符模糊也捞不到（差异字常在首字，端字护栏一收紧就失效）。
而这类比喻式表述是开放集合，逐个补词永远补不完 —— 正是 LLM 擅长的部分。

设计约束（见规格 §5）
--------------------
1. **只处理未解释分句**：词法层已命中的分句不重判，省 token 且避免 LLM 推翻高置信结果。
2. **闭集判定**：只允许输出 95 个原子 id，不允许自创。
3. **span 回原文校验**：LLM 必须给出原文中逐字出现的片段，`text.find` 找不到即丢弃。
   这一条把「幻觉出一个不存在的症状」挡在门外。
4. **失败即降级**：无 key、超时、JSON 不合法，一律返回空列表，主流程照跑。
5. 响应走 `agent/llm.py` 的内容哈希缓存，重复评测不再花钱。

本模块不做任何 KB 修改，只往 `SymptomHit` 里追加 `match="llm"`（conf 0.85）的命中。
"""

from __future__ import annotations

import json
import re

from .llm import LLMConfig, LLMError, chat
from .models import SymptomHit
from .normalize import CONF_LLM, _clauses, _negated
from .store import Knowledge

# 单分句最多采纳条数：一句话堆 5 个症状更可能是模型在"补全"而不是在读
MAX_PER_CLAUSE = 3
# span 长度上限，防止模型返回整句
MAX_SPAN = 16

_SYSTEM = """你是中医脾胃病门诊的症状标注员。任务：从患者原话里找出症状，映射到给定编号。

规则：
1. 只能使用清单里出现的编号，不得自创，不得使用清单外的名称。
2. 每条必须给出原文中**逐字出现**的片段作为 span（2~12 字），不得改写、不得跨标点拼接。
3. 否定不标：患者说「不反酸」「没那么胀」时，不要标反酸、胀满。
4. 不标推断：不要因为「松开裤腰带」就标腹胀，只标患者明确说出的感受。
5. 修饰关系单独标：如「一吃凉的就犯」→遇冷加重，「吃完饭更胀」→餐后加重，
   「一生气就明显」→情志不畅加重。这类修饰与主症状可以同时标。
   **方向不能反**：「吃点东西能压下去」「饿的时候更疼」「歇会儿能好」是缓解关系，
   不是餐后加重；「跑得急」不等于情志不畅。
6. 比喻要还原：如「吃完就鼓包」→胃脘痞满，「胸口火辣辣」→烧心，
   「嗓子像卡东西」→咽部异物感，「大便干得像石头」→排便困难。
7. 宁缺勿滥：同样的意思不要拆成两条；把握不大就不标，错标比漏标代价大。
8. 分句后用括号标了「已标：X」的，表示该分句里 X 已被识别。**不要重复输出 X**，
   请补它漏掉的症状，尤其是修饰关系（诱因、加重/缓解因素、时间、频次）。
   例：「一受凉就肚子疼（已标：腹痛）」→ 只补遇冷加重。
9. 只输出 JSON 数组，不要解释、不要代码块围栏。没有命中就输出 []。

输出格式：[{"atom_id":"L1-S004","span":"隐隐地疼"}]"""


def _atom_table(kb: Knowledge) -> str:
    lines = []
    for s in kb.l1["symptoms"]:
        if not s["id"].startswith("L1-S"):
            continue  # 舌脉原子不走文本输入
        d = (s.get("definition") or "").strip().replace("\n", "")
        lines.append(f"{s['id']} | {s['name']} | {d[:36]}")
    return "\n".join(lines)


def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"```\s*$", "", s)
    return s.strip()


def unresolved_clauses(text: str, hits: list[SymptomHit]) -> list[tuple[int, int]]:
    """没有任何词法命中覆盖到的分句。"""
    spans = [h.span for h in hits if h.span]
    out = []
    for cs, ce in _clauses(text):
        if not any(s < ce and e > cs for s, e in spans):
            out.append((cs, ce))
    return out


def _clause_atoms(text: str, cs: int, ce: int, hits: list[SymptomHit]) -> list[SymptomHit]:
    return [h for h in hits if h.span and cs <= h.span[0] and h.span[1] <= ce]


def _validate(raw: str, text: str, targets: list[tuple[int, int]],
              kb: Knowledge, existing: set[str]) -> tuple[list[SymptomHit], str]:
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, ValueError):
        return [], "reject:json"
    if not isinstance(data, list):
        return [], "reject:not_list"

    out: list[SymptomHit] = []
    per_clause: dict[int, int] = {}
    dropped = 0

    for item in data:
        if not isinstance(item, dict):
            dropped += 1
            continue
        atom_id = str(item.get("atom_id", "")).strip()
        span = str(item.get("span", "")).strip()
        if atom_id not in kb.symptoms or atom_id in existing:
            dropped += 1
            continue
        if not span or len(span) > MAX_SPAN or span not in text:
            dropped += 1          # 幻觉 span：原文里没有这段字
            continue

        # span 必须落在某个待判定分句内，且该分句配额未满
        start = text.find(span)
        clause_idx = next((i for i, (cs, ce) in enumerate(targets)
                           if cs <= start and start + len(span) <= ce), None)
        if clause_idx is None:
            dropped += 1
            continue
        if per_clause.get(clause_idx, 0) >= MAX_PER_CLAUSE:
            dropped += 1
            continue
        if _negated(text, start):
            dropped += 1
            continue

        per_clause[clause_idx] = per_clause.get(clause_idx, 0) + 1
        existing.add(atom_id)
        out.append(SymptomHit(
            atom_id=atom_id,
            name=kb.atom(atom_id)["name"],
            source="text",
            confidence=CONF_LLM,
            raw=span,
            span=(start, start + len(span)),
            match="llm",
        ))

    return out, f"ok:{len(out)}" + (f"/drop{dropped}" if dropped else "")


def arbitrate(text: str, hits: list[SymptomHit], kb: Knowledge,
              cfg: LLMConfig | None = None,
              scope: str = "all") -> tuple[list[SymptomHit], str]:
    """返回 (新增命中, 状态说明)。任何异常都降级为空列表，不抛。

    scope="all"（默认）：所有分句都送，并在提示里标出该分句已识别的症状，
        让 LLM 只补遗漏与修饰关系。必须用 all —— 只用未命中分句时，
        「一受凉就肚子疼」里 `肚子疼` 已命中，整句被当作已解释，
        `遇冷加重` 这种修饰关系就永远补不上（独立集上 6 处漏识别源于此）。
    scope="unresolved"：只送完全没命中的分句，省 token 但会漏修饰关系。
    """
    targets = list(_clauses(text)) if scope == "all" else unresolved_clauses(text, hits)
    if not targets:
        return [], "skip:all_resolved"

    cfg = cfg or LLMConfig(temperature=0.0)
    if not cfg.available():
        return [], "skip:no_key"

    lines = []
    for i, (cs, ce) in enumerate(targets):
        known = _clause_atoms(text, cs, ce, hits)
        tag = f"（已标：{'、'.join(h.name for h in known)}）" if known else ""
        lines.append(f"[{i + 1}] {text[cs:ce]}{tag}")
    target_text = "\n".join(lines)
    user = (
        f"症状清单（编号 | 名称 | 定义）：\n{_atom_table(kb)}\n\n"
        f"患者原话：{text}\n\n"
        f"需要判定的分句：\n{target_text}\n\n"
        f"只输出 JSON 数组。"
    )
    try:
        raw = chat(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": user}],
            cfg,
        )
    except (LLMError, OSError, TimeoutError) as exc:
        # 把原因带到 trace 里：额度耗尽、key 失效、超时，处置方式完全不同，
        # 只写 "error" 会让排查从日志开始而不是从提示开始。
        reason = " ".join(str(exc).split())[:80]
        return [], f"skip:error({type(exc).__name__}: {reason})"

    existing = {h.atom_id for h in hits}
    return _validate(raw, text, targets, kb, existing)
