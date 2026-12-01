"""从发布包读原子，复刻线上 ``repo.atoms()`` 的数据形状。

线上这一层是 ``tcm_inference/graph/memory.py`` 的 ``InMemoryRepository``：
``atoms()`` 返回 ``{atom_id: {**原子记录, "modifier": bool}}``，其中 ``modifier``
**不在** ``l1_symptoms.json`` 里，而是由「l1 自带 patterns 的原子」与
``symptom_patterns.json`` 的 ``atom`` 字段合并算出来的。短清单的
「修饰原子常驻」就依赖这个标记，抄漏了会让召回池少 11 个常驻原子。

这里只做这一件事，不复制仓储的其它接口——实验不需要。
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import Any

L1_FILE = "knowledge/l1_symptoms.json"
PATTERNS_FILE = "knowledge/symptom_patterns.json"
MANIFEST_FILE = "manifest.json"


class BundleAtoms:
    """最小仓储：只实现 ``atoms()``，供快照里的召回代码调用。"""

    def __init__(self, bundle_dir: str | Path) -> None:
        self.root = Path(bundle_dir)
        if not (self.root / L1_FILE).is_file():
            raise FileNotFoundError(f"不是发布包目录（缺 {L1_FILE}）：{self.root}")

    def _load(self, rel: str) -> dict:
        return json.loads((self.root / rel).read_text(encoding="utf-8"))

    @cached_property
    def version(self) -> str:
        path = self.root / MANIFEST_FILE
        if not path.is_file():
            return "unknown"
        doc = json.loads(path.read_text(encoding="utf-8"))
        return str(doc.get("bundle_version") or doc.get("version") or "unknown")

    @cached_property
    def _l1(self) -> list[dict]:
        return list(self._load(L1_FILE).get("symptoms") or [])

    @cached_property
    def _modifier_ids(self) -> set[str]:
        """与 ``InMemoryRepository._modifier_ids`` 同口径。"""
        ids = {a["id"] for a in self._l1 if a.get("patterns")}
        ids |= {p["atom"] for p in self._load(PATTERNS_FILE).get("patterns") or []}
        return ids

    @cached_property
    def _index(self) -> dict[str, dict]:
        return {
            a["id"]: {**a, "modifier": a["id"] in self._modifier_ids}
            for a in self._l1
        }

    def atoms(self) -> dict[str, dict]:
        return self._index

    def atom(self, atom_id: str) -> dict:
        try:
            return self._index[atom_id]
        except KeyError:
            raise KeyError(f"未知原子: {atom_id!r}") from None


def describe(repo: Any) -> str:
    """一句话说明知识包版本与原子规模，写进实验报告用。"""
    atoms = repo.atoms()
    l1 = [a for a in atoms.values() if a["id"].startswith("L1-S")]
    mods = [a for a in l1 if a.get("modifier")]
    return f"bundle={repo.version} atoms={len(atoms)} L1-S={len(l1)} modifier={len(mods)}"
