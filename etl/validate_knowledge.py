"""知识层交叉校验。

检查 knowledge/ 下三份文件之间的引用完整性与内部一致性。
任何 ERR 都必须修掉；WARN 为提示，不阻塞。

运行
----
    uv run python etl/validate_knowledge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KN = ROOT / "knowledge"

ERRORS: list[str] = []
WARNS: list[str] = []


def err(msg: str) -> None:
    ERRORS.append(msg)


def warn(msg: str) -> None:
    WARNS.append(msg)


def load(name: str) -> dict:
    return json.loads((KN / name).read_text(encoding="utf-8"))


def main() -> None:
    l1 = load("l1_symptoms.json")
    syn = load("syndromes.json")
    herbs = load("herb_properties.json")
    safety = load("safety_rules.json")

    l1_index = {s["id"]: s for s in l1["symptoms"]}
    if len(l1_index) != len(l1["symptoms"]):
        err("l1_symptoms.json 存在重复 id")

    groups = syn.get("groups", {})
    syndrome_ids = {s["id"] for s in syn["syndromes"]}

    herb_index: dict[str, dict] = {}
    for h in herbs["herbs"]:
        herb_index.setdefault(h["name"], h)
        for a in h.get("aliases") or []:
            herb_index.setdefault(a, h)

    resolution: dict[str, str] = herbs.get("name_resolution", {})

    def resolve_herb(name: str) -> dict | None:
        """方剂书写名 -> 药材记录，走 build_herbs 落盘的归一表。"""
        if name in herb_index:
            return herb_index[name]
        canon = resolution.get(name)
        if canon and canon in herb_index:
            return herb_index[canon]
        return None

    # ---- 1. 证型引用的 atom / group 必须存在 ----
    used_atoms: set[str] = set()

    def check_ref(ref: dict, where: str) -> None:
        if "atom" in ref:
            atom = ref["atom"]
            if atom not in l1_index:
                err(f"{where}: 引用不存在的 L1 {atom}")
            used_atoms.add(atom)
        elif "group" in ref:
            g = ref["group"]
            if g not in groups:
                err(f"{where}: 引用不存在的 group {g}")
            else:
                for a in groups[g]["atoms"]:
                    if a not in l1_index:
                        err(f"{where}: group {g} 含不存在的 L1 {a}")
                    used_atoms.add(a)
        else:
            err(f"{where}: 引用既无 atom 也无 group")

    for s in syn["syndromes"]:
        if len(s["primary"]) != 2:
            err(f"{s['id']} {s['name']}: 主症项数为 {len(s['primary'])}，指南规定应为 2")
        if not 2 <= len(s["secondary"]) <= 5:
            err(f"{s['id']} {s['name']}: 次症项数为 {len(s['secondary'])}，超出指南范围 2-5")

        for kind in ("primary", "secondary"):
            for item in s[kind]:
                where = f"{s['id']}.{kind}{item['no']}"
                for alt in item.get("alternatives", []):
                    check_ref(alt, where)
                for mod in item.get("modifiers") or []:
                    check_ref(mod, where)

        for which in ("color", "coating"):
            t = s["tongue"][which]
            for a in t["atoms"]:
                if a not in l1_index:
                    err(f"{s['id']}.tongue.{which}: 引用不存在的 L1 {a}")
                used_atoms.add(a)

        for a in s["pulse"]["atoms"]:
            if a not in l1_index:
                err(f"{s['id']}.pulse: 引用不存在的 L1 {a}")
            used_atoms.add(a)

        # 组成药名必须能在药材表解析
        for f in s["formulas"]:
            for herb in f.get("composition") or []:
                if resolve_herb(herb) is None:
                    warn(f"{s['id']} {f['name']}: 组成药「{herb}」未在 herb_properties 中找到")
            for m in f.get("modifications") or []:
                for a in m.get("when_atoms") or []:
                    if a not in l1_index:
                        err(f"{s['id']} {f['name']}.加减: 引用不存在的 L1 {a}")
            if f.get("enabled") and not f.get("composition"):
                err(f"{s['id']} {f['name']}: 已启用但无组成")

    # ---- 2. 证型完整性 ----
    if len(syn["syndromes"]) != 5:
        err(f"证型数为 {len(syn['syndromes'])}，指南为 5")
    expected = {"FD-01", "FD-02", "FD-03", "FD-04", "FD-05"}
    if syndrome_ids != expected:
        err(f"证型 id 集合不符：{sorted(syndrome_ids)}")

    # ---- 3. safety_rules 引用检查 ----
    for rule in safety["symptom_taboo"]["rules"]:
        for lid in rule.get("l1_ids") or []:
            if lid not in l1_index:
                err(f"{rule['id']}: 引用不存在的 L1 {lid}")
        for sid in rule.get("syndrome_ids") or []:
            if sid not in syndrome_ids:
                err(f"{rule['id']}: 引用不存在的证型 {sid}")

    for sect in ("incompatibility_18", "antagonism_19"):
        key = "pairs" if sect == "incompatibility_18" else "pairs"
        for pair in safety[sect][key]:
            for herb in pair["a"] + pair["b"]:
                if resolve_herb(herb) is None:
                    warn(f"{pair['id']}: 禁忌药「{herb}」不在药材表（多为濒危或管制药材，属预期）")

    for pair in safety["incompatibility_18"].get("extended_pairs", []):
        for herb in pair["a"] + pair["b"]:
            if resolve_herb(herb) is None:
                warn(f"{pair['id']}: 禁忌药「{herb}」不在药材表")

    for level in ("forbidden", "caution"):
        missing = [h for h in safety["pregnancy"][level]["herbs"] if resolve_herb(h) is None]
        if missing:
            warn(f"pregnancy.{level}: {len(missing)} 味不在药材表：{missing[:8]}")

    # ---- 4. 内部一致性 ----
    # 毒性政策引用的药材应确实有毒
    for herb in safety["toxicity_policy"]["special_processing"]:
        rec = resolve_herb(herb)
        if not rec:
            warn(f"toxicity_policy: 「{herb}」不在药材表")
        elif rec["toxicity_level"] == 0:
            err(f"toxicity_policy: 「{herb}」在药材表中标记为无毒，与特殊处理要求矛盾")

    # 舌象原子的 cap 必须存在
    for s in l1["symptoms"]:
        if s["axis"] in ("舌象", "脉象") and "recognition_cap" not in s:
            err(f"{s['id']} {s['name']}: 缺少 recognition_cap")
        if s["axis"] == "问诊" and "recognition_cap" in s:
            err(f"{s['id']} {s['name']}: 问诊项不应有 recognition_cap")

    # ---- 5. 覆盖率报告 ----
    orphans = [i for i in l1_index if i not in used_atoms]
    if orphans:
        names = [f"{i}({l1_index[i]['name']})" for i in sorted(orphans)]
        warn(f"未被 5 证型判据引用的 L1 {len(orphans)} 项（舌形/苔质扩展项，按设计保留）：{names}")

    # 证型舌脉可及性（项级 cap = 该项原子 cap 的最小值；舌色/苔/脉 三项，上限 3.0）
    print("\n证型舌脉可及上限 Σcap（项级取原子最小值，三项上限 3.0）：")
    for s in syn["syndromes"]:
        def item_cap(atoms: list[str]) -> float:
            return min(l1_index[a]["recognition_cap"] for a in atoms)

        c_color = item_cap(s["tongue"]["color"]["atoms"])
        c_coat = item_cap(s["tongue"]["coating"]["atoms"])
        c_pulse = item_cap(s["pulse"]["atoms"])
        sigma = round(c_color + c_coat + c_pulse, 2)
        flag = "  ← 全部不可得，卸掉权重" if sigma == 0 else ""
        print(f"  {s['id']} {s['name']:<12} 舌色{c_color} 苔{c_coat} 脉{c_pulse} → Σcap={sigma}{flag}")

    print(f"\n药材 {herbs['counts']['total']} 味，有毒 {herbs['counts']['toxic']} 味")
    print(f"L1 症状 {l1['counts']['total']} 项，被证型引用 {len(used_atoms)} 项")

    print(f"\nERR {len(ERRORS)} 项")
    for e in ERRORS:
        print("  ✗", e)
    print(f"WARN {len(WARNS)} 项")
    for w in WARNS:
        print("  ·", w)

    sys.exit(1 if ERRORS else 0)


if __name__ == "__main__":
    main()
