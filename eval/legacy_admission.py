"""2026-11-14 改造**前**的准入规则快照（历史口径）。

准入层在 2026-11-14 被重写（删词表准入、修「饮」误杀 / 单字「疟」、
药味门槛 3→2、组成切分修正、anchor 豁免贯穿全关卡）。本模块把旧规则原样
冻结下来，供 `eval/verify_admission.py` 与 `eval/admission_experiment.py`
继续复现历史对照口径——审计结论要能被复核，就不能随代码演进漂移。

新代码请用 `etl/build_ancient_index.py` 的 `build_clean_pool` 与
`parse_composition`。
"""

from __future__ import annotations

import re

LEGACY_ADMISSION_TERMS = [
    "脾胃", "胃脘", "心下痞", "不思饮食", "纳呆", "呕吐", "呃逆", "反酸",
    "泄泻", "便溏", "便秘", "肠鸣", "腹胀", "腹痛", "嗳气", "嘈杂",
    "吞酸", "痞满", "饮食不进", "胸膈",
]
LEGACY_MODERN_FORM = re.compile(
    r"(合剂|片|胶囊|颗粒|口服液|注射液|软胶囊|滴丸|微丸|喷雾剂|冲剂)$"
)
# 旧式含单字「饮|露|茶|面」，误杀以「饮」结尾的经典方剂名（实测 293 首）
LEGACY_FOOD_FORM = re.compile(r"(粥|羹|糊|露|茶|糕|饼|面|饭|馒头|酒|饮子?)$")
LEGACY_MODERN_NAME = re.compile(
    r"(胃灵|胃康|胃乐|健胃消食|开胃健脾|复方|胶囊|颗粒)")
LEGACY_MODERN_FUNC = re.compile(r"用于|适用于|具有.{0,6}作用")
LEGACY_MODERN_USAGE = re.compile(
    r"口服|一次|一日|每日|每服|水蜜丸|大蜜丸|规格|批准文号")
LEGACY_CLASSIC_LEAD = re.compile(r"治|主|主治|主之")
# 旧式含单字「疟」，误杀「太阴脾疟」等中焦湿热方
LEGACY_OTHER_DEPT = re.compile(
    r"(经行|月经|带下|胎动|妊娠|产后|雀目|眼目|目赤|目昏|疮疡|痈疽|"
    r"痔疮|痔漏|鹅掌风|癣|疹|痘|惊风|搐搦|瘟疫|时行|疟疾|疟|跌打|骨折|"
    r"金疮|汤火|烧伤|喉痹|乳痈|瘰疬|麻风|杨梅疮)"
)
LEGACY_MIN_HERBS = 3

_LEGACY_DOSAGE_TAIL = re.compile(
    r"[\s\d\.．,，]*[0-9０-９一二三四五六七八九十百半]+[\s\.．]*"
    r"(g|G|克|千克|两|钱|分|厘|斤|升|合|枚|片|个|只|具|条|寸|ml|毫升|撮|握|斗|升许)+.*$"
)
_LEGACY_PAREN = re.compile(r"[（(][^）)]*[）)]")
_LEGACY_SPLIT = re.compile(r"[、，,；;。\s]+")


def legacy_parse_composition(raw: str) -> list[str]:
    """旧版切分：括号内容**删除**（会致药名粘连，异功散 5 味只切出 2 段）。"""
    text = _LEGACY_PAREN.sub("", raw or "")
    out: list[str] = []
    for chunk in _LEGACY_SPLIT.split(text):
        name = _LEGACY_DOSAGE_TAIL.sub("", chunk).strip(" 　.。")
        if not name or not (2 <= len(name) <= 8) or name in out:
            continue
        out.append(name)
    return out


def build_legacy_pool(docs: list[dict], anchors: set[str] | None = None) -> list[int]:
    """旧版准入池：词表命中 ∪ anchor，且 anchor 只豁免词表与科属两关。"""
    anchors = anchors or set()
    out: list[int] = []
    for i, d in enumerate(docs):
        f = d["function"] or ""
        is_anchor = d["name"] in anchors
        if not is_anchor and not any(t in f for t in LEGACY_ADMISSION_TERMS):
            continue
        if (LEGACY_MODERN_FORM.search(d["name"]) or LEGACY_FOOD_FORM.search(d["name"])
                or LEGACY_MODERN_NAME.search(d["name"])):
            continue
        usage = d["usage"] or ""
        if (LEGACY_MODERN_FUNC.search(f) and LEGACY_MODERN_USAGE.search(usage)
                and not LEGACY_CLASSIC_LEAD.search(f)):
            continue
        if not is_anchor and LEGACY_OTHER_DEPT.search(f):
            continue
        if len(legacy_parse_composition(d["composition_raw"])) < LEGACY_MIN_HERBS:
            continue
        out.append(i)
    return out
