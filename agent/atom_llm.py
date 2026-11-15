"""LLM 仲裁层：闭集判定 + span 回原文校验。

为什么是「闭集 + 回证」
----------------------
患者说的是比喻（「吃完就鼓包」「胸口火辣辣」），词表覆盖不到，但直接放开让模型
自由发挥就会幻觉。折中办法是把任务压成**在给定清单内做选择**，并要求它指出
**原文里哪几个字** —— 后者把「幻觉」变成可机检的东西：`text.find(span)` 找不到就丢。

设计决策与证据见
`docs/superpowers/specs/2026-11-15-atom-prompt-and-shortlist-design.md`：

- 用**症状名称**而不是 `L1-Sxxx` 作标识（token 少 24%，F1 略高）
- 表里**不放定义**（加回只 +0.001 F1，却让 prompt 涨 46%）
- **不给分句列表**，只用一句「请逐分句检查」（列表内容与原文重复，不承载信息）
- **保留 span**（去掉可省 8.8% token，但 precision 掉 0.028）

本模块不碰词法结果：调用方决定把哪些名称交给它，它只回答「这段文字表达了其中哪些」。
一切异常都降级为空列表，由调用方决定是否回退到词法路径。
"""

from __future__ import annotations

import json
import re
from collections import Counter

from .llm import LLMConfig, LLMError, chat
from .models import SymptomHit
from .normalize import CONF_LLM, _clauses, _negated
from .store import Knowledge

# 单分句最多采纳条数（span 必须落在同一分句内才计数）
MAX_PER_CLAUSE = 3
# span 长度上限，防止模型返回整句
MAX_SPAN = 16
# 走文本输入的原子前缀；舌象/脉象原子不进 prompt
TEXT_ATOM_PREFIX = "L1-S"

_SYSTEM = """你是中医脾胃病门诊的症状标注员。任务：从患者原话里找出症状，映射到清单里的名称。

规则：
1. 只能使用清单里出现的名称，必须逐字照抄，不得改写、简写或自创。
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
8. 只输出 JSON 数组，不要解释、不要代码块围栏。没有命中就输出 []。

输出格式：[{"atom":"胃脘隐痛","span":"隐隐地疼"}]"""


def query_atoms(kb: Knowledge) -> list[dict]:
    """参与文本匹配的原子（按 KB 顺序，保证表内容确定）。"""
    return [s for s in kb.l1["symptoms"] if s["id"].startswith(TEXT_ATOM_PREFIX)]


def atom_table(kb: Knowledge, names: list[str] | None = None,
               with_defs: bool = False) -> str:
    """渲染症状清单。标题由本函数生成，不能写死「名称 | 定义」。

    早期版本把标题写死成「编号 | 名称 | 定义」，换成紧凑格式后标题与实际内容
    矛盾（说有定义却没有）—— 这类不一致会让模型误以为输入被截断。
    """
    atoms = query_atoms(kb)
    if names is not None:
        wanted = set(names)
        atoms = [s for s in atoms if s["name"] in wanted]
    header = "症状清单（名称 | 定义）：" if with_defs else "症状清单（名称）："
    rows = []
    for s in atoms:
        if with_defs:
            rows.append(f"{s['name']}｜{(s.get('definition') or '')[:36]}")
        else:
            rows.append(s["name"])
    return header + "\n" + "\n".join(rows)


def _strip_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"```\s*$", "", s)
    return s.strip()


def _parse(raw: str) -> list | None:
    try:
        data = json.loads(_strip_fence(raw))
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, list) else None


def _validate(raw: str, text: str, targets: list[tuple[int, int]], kb: Knowledge,
              allowed: set[str] | None = None) -> tuple[list[SymptomHit], str]:
    """五道校验，并按错误类型分别计数。

    错误类型分开记是刻意的：`unknown_name`（编了个不存在的症状）、
    `out_of_scope`（越出本次清单）、`bad_span`（编了个不存在的原文片段）
    性质完全不同，混成一个 dropped 数就查不出是哪一环坏了。
    """
    data = _parse(raw)
    if data is None:
        return [], "reject:json"

    errors: Counter = Counter()
    out: list[SymptomHit] = []
    per_clause: dict[int, int] = {}
    seen: set[str] = set()

    for item in data:
        if not isinstance(item, dict):
            errors["malformed"] += 1
            continue
        name = str(item.get("atom", "")).strip()
        span = str(item.get("span", "")).strip()

        atom_id = kb.name_index.get(name)
        if atom_id is None:
            errors["unknown_name"] += 1
            continue
        if allowed is not None and name not in allowed:
            errors["out_of_scope"] += 1
            continue
        if not span or len(span) > MAX_SPAN or span not in text:
            errors["bad_span"] += 1
            continue

        start = text.find(span)
        clause_idx = next((i for i, (cs, ce) in enumerate(targets)
                           if cs <= start and start + len(span) <= ce), None)
        if clause_idx is None:
            errors["outer_clause"] += 1
            continue
        if per_clause.get(clause_idx, 0) >= MAX_PER_CLAUSE:
            errors["over_quota"] += 1
            continue
        if _negated(text, start):
            errors["negated"] += 1
            continue
        if atom_id in seen:
            errors["duplicate"] += 1
            continue

        per_clause[clause_idx] = per_clause.get(clause_idx, 0) + 1
        seen.add(atom_id)
        out.append(SymptomHit(
            atom_id=atom_id,
            name=name,
            source="text",
            confidence=CONF_LLM,
            raw=span,
            span=(start, start + len(span)),
            match="llm",
        ))

    status = f"ok:{len(out)}"
    for kind, n in sorted(errors.items()):
        status += f"/{kind}:{n}"
    return out, status


def arbitrate(text: str, kb: Knowledge, cfg: LLMConfig | None = None,
              names: list[str] | None = None,
              with_defs: bool = False) -> tuple[list[SymptomHit], str]:
    """返回 (命中, 状态)。任何异常都降级为空列表，不抛。

    names=None 表示给全表；否则只渲染这些名称（短清单）。
    状态前缀 `ok:` 才算成功；`skip:` / `reject:` 由调用方决定是否回退。
    """
    if not text:
        return [], "skip:empty"

    cfg = cfg or LLMConfig(temperature=0.0)
    if not cfg.available():
        return [], "skip:no_key"

    user = (
        f"{atom_table(kb, names=names, with_defs=with_defs)}\n\n"
        f"患者原话：{text}\n\n"
        f"请逐分句检查，不要漏掉任何分句。\n\n"
        f"只输出 JSON 数组。"
    )
    try:
        raw = chat(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": user}],
            cfg,
        )
    except (LLMError, OSError, TimeoutError) as exc:
        # 把原因带到 trace：额度耗尽、key 失效、超时，处置方式完全不同，
        # 只写 "error" 会让排查从日志开始而不是从提示开始。
        reason = " ".join(str(exc).split())[:80]
        return [], f"skip:error({type(exc).__name__}: {reason})"

    return _validate(raw, text, _clauses(text), kb,
                     set(names) if names is not None else None)
