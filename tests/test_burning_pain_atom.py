"""「胃脘灼痛」独立原子：保留指南原文的灼热限定。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def test_burning_pain_is_an_independent_atom():
    atoms = {a["id"]: a for a in _load("knowledge/l1_symptoms.json")["symptoms"]}
    assert atoms["L1-S070"]["name"] == "胃脘灼痛"
    assert atoms["L1-S070"]["axis"] == "问诊"
    assert "胃脘灼痛" not in atoms["L1-S003"]["colloquial"]


def test_guideline_criteria_point_to_the_independent_atom():
    syn = {s["id"]: s for s in _load("knowledge/syndromes.json")["syndromes"]}
    s06 = next(i for i in syn["S-06"]["primary"] if i["text"] == "胃脘灼痛")
    s14 = next(i for i in syn["S-14"]["secondary"] if i["text"] == "胃脘灼痛")
    assert s06["alternatives"] == [{"atom": "L1-S070"}]
    assert s14["alternatives"] == [{"atom": "L1-S070"}]
    assert "modifiers" not in s06
