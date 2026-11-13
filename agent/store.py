"""知识层加载与索引。

所有文件 I/O 集中在这里，其余 stage 保持纯函数。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE = ROOT / "knowledge"


def _load(name: str) -> dict:
    return json.loads((KNOWLEDGE / name).read_text(encoding="utf-8"))


@dataclass
class Knowledge:
    l1: dict
    syndromes: dict
    herbs: dict
    safety: dict
    _l1_index: dict = field(default_factory=dict, repr=False)
    _herb_index: dict = field(default_factory=dict, repr=False)
    _resolution: dict = field(default_factory=dict, repr=False)

    # ---- L1 ----
    @cached_property
    def symptoms(self) -> dict[str, dict]:
        if not self._l1_index:
            self._l1_index = {s["id"]: s for s in self.l1["symptoms"]}
        return self._l1_index

    @cached_property
    def groups(self) -> dict[str, dict]:
        return self.syndromes.get("groups", {})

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

        收录三类词：L1 正名、患者口语说法、L2 古籍术语。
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

        for bucket in idx.values():
            bucket.sort(key=lambda x: -x[1])
        return idx

    @cached_property
    def pattern_index(self) -> list[tuple[re.Pattern[str], str]]:
        """修饰类症状的正则模式。

        「生气后加重」与「生气后更明显」是同一件事，逐条枚举变体必然漏，
        这类症状用模式匹配（见 L1 的 patterns 字段）。
        """
        out: list[tuple[re.Pattern[str], str]] = []
        for s in self.l1["symptoms"]:
            for p in s.get("patterns") or []:
                out.append((re.compile(p), s["id"]))
        return out


def load_knowledge() -> Knowledge:
    return Knowledge(
        l1=_load("l1_symptoms.json"),
        syndromes=_load("syndromes.json"),
        herbs=_load("herb_properties.json"),
        safety=_load("safety_rules.json"),
    )
