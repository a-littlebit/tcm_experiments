"""知识层加载与索引。

所有文件 I/O 集中在这里，其余 stage 保持纯函数。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE = ROOT / "knowledge"


def _load(name: str) -> dict:
    return json.loads((KNOWLEDGE / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def expansions() -> dict[str, list[str]]:
    """口语扩词表。缺失时退化为空表（老快照 / 精简部署仍可跑）。"""
    path = KNOWLEDGE / "colloquial_expansions.json"
    if not path.exists():
        return {}
    return dict(_load("colloquial_expansions.json").get("atoms") or {})


@lru_cache(maxsize=1)
def extra_patterns() -> tuple[dict, ...]:
    """补充正则模式。缺失时退化为空表。"""
    path = KNOWLEDGE / "symptom_patterns.json"
    if not path.exists():
        return ()
    return tuple(_load("symptom_patterns.json").get("patterns") or [])


@dataclass
class Knowledge:
    l1: dict
    syndromes: dict
    herbs: dict
    safety: dict
    _l1_index: dict = field(default_factory=dict, repr=False)
    _herb_index: dict = field(default_factory=dict, repr=False)
    _resolution: dict = field(default_factory=dict, repr=False)
    # 消融开关：只供 eval 做机制拆解，生产路径保持默认 True。
    # 三者都只影响文本归一（term_index / pattern_index / from_text），不影响判据与选方。
    use_expansions: bool = True
    use_fuzzy: bool = True
    use_extra_patterns: bool = True

    # ---- L1 ----
    @cached_property
    def symptoms(self) -> dict[str, dict]:
        if not self._l1_index:
            self._l1_index = {s["id"]: s for s in self.l1["symptoms"]}
        return self._l1_index

    @cached_property
    def groups(self) -> dict[str, dict]:
        return self.syndromes.get("groups", {})

    @cached_property
    def name_index(self) -> dict[str, str]:
        """名称 -> atom_id。LLM 直接用名称当标识，这张表负责回填。

        要求 95 个名称全局唯一：重名会让 Model 输出无法回填，且校验层无法区分。
        唯一性由 tests/test_atom_table.py 守着，改库时直接红。
        """
        idx: dict[str, str] = {}
        for s in self.l1["symptoms"]:
            name = s["name"]
            if name in idx:
                raise ValueError(
                    f"症状名称重复：{name!r}（{idx[name]} 与 {s['id']}）。"
                    "LLM 以名称为标识，重名会导致回填歧义。"
                )
            idx[name] = s["id"]
        return idx

    def atom(self, atom_id: str) -> dict:
        return self.symptoms[atom_id]

    def recognition_cap(self, atom_id: str) -> float:
        return float(self.symptoms[atom_id].get("recognition_cap", 1.0))

    # ---- 药材 ----
    @cached_property
    def herb_index(self) -> dict[str, dict]:
        if not self._herb_index:
            idx: dict[str, dict] = {}
            for h in self.herbs["herbs"]:
                idx.setdefault(h["name"], h)
                for a in h.get("aliases") or []:
                    idx.setdefault(a, h)
            self._herb_index = idx
        return self._herb_index

    @cached_property
    def name_resolution(self) -> dict[str, str]:
        if not self._resolution:
            self._resolution = dict(self.herbs.get("name_resolution") or {})
        return self._resolution

    def resolve_herb(self, name: str) -> dict | None:
        """方剂书写名（含炮制前缀）-> 药材记录。"""
        hit = self.herb_index.get(name)
        if hit:
            return hit
        canon = self.name_resolution.get(name)
        if canon:
            return self.herb_index.get(canon)
        return None

    def canonical_herb(self, name: str) -> str | None:
        rec = self.resolve_herb(name)
        return rec["name"] if rec else None

    # ---- 文本匹配索引 ----
    @cached_property
    def term_index(self) -> dict[str, list[tuple[str, float]]]:
        """term -> [(atom_id, confidence)]，同名词按置信度降序。

        收录四类词：L1 正名、患者口语说法、L2 古籍术语、扩词表（colloquial_expansions）。
        """
        idx: dict[str, list[tuple[str, float]]] = {}

        def add(term: str, atom_id: str, conf: float) -> None:
            if not term or len(term) < 2:
                return  # 单字词噪声过大，不参与匹配
            bucket = idx.setdefault(term, [])
            if (atom_id, conf) not in bucket:
                bucket.append((atom_id, conf))

        for s in self.l1["symptoms"]:
            add(s["name"], s["id"], 1.0)
            for c in s.get("colloquial") or []:
                add(c, s["id"], 0.95)
            for m in s.get("l2_matches") or []:
                add(m["term"], s["id"], 0.8)
                add(m["name"], s["id"], 0.8)

        if self.use_expansions:
            for atom_id, extra in expansions().items():
                if atom_id not in self.symptoms:
                    raise KeyError(f"colloquial_expansions 里的 {atom_id} 不在 L1 原子表中")
                for term in extra:
                    add(term, atom_id, 0.95)

        for bucket in idx.values():
            bucket.sort(key=lambda x: -x[1])
        return idx

    @cached_property
    def pattern_index(self) -> list[tuple[re.Pattern[str], str]]:
        """修饰类症状的正则模式。

        「生气后加重」与「生气后更明显」是同一件事，逐条枚举变体必然漏，
        这类症状用模式匹配（见 L1 的 patterns 字段 + symptom_patterns.json）。
        """
        out: list[tuple[re.Pattern[str], str]] = []
        for s in self.l1["symptoms"]:
            for p in s.get("patterns") or []:
                out.append((re.compile(p), s["id"]))
        if self.use_extra_patterns:
            for item in extra_patterns():
                if item["atom"] not in self.symptoms:
                    raise KeyError(f"symptom_patterns 里的 {item['atom']} 不在 L1 原子表中")
                out.append((re.compile(item["regex"]), item["atom"]))
        return out


def load_knowledge(
    *,
    use_expansions: bool = True,
    use_fuzzy: bool = True,
    use_extra_patterns: bool = True,
) -> Knowledge:
    return Knowledge(
        l1=_load("l1_symptoms.json"),
        syndromes=_load("syndromes.json"),
        herbs=_load("herb_properties.json"),
        safety=_load("safety_rules.json"),
        use_expansions=use_expansions,
        use_fuzzy=use_fuzzy,
        use_extra_patterns=use_extra_patterns,
    )
