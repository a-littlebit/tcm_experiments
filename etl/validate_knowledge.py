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
        # 不同指南的主症项数不同（FD 均为 2；慢性胃炎有 3 项者），故只做区间校验
        if not 2 <= len(s["primary"]) <= 3:
            err(f"{s['id']} {s['name']}: 主症项数为 {len(s['primary'])}，应为 2-3")
        if not 2 <= len(s["secondary"]) <= 6:
            err(f"{s['id']} {s['name']}: 次症项数为 {len(s['secondary'])}，应为 2-6")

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
    # 证型数量与 id 集合以 scope 声明为准：扩展时改数据不会漏改断言，
    # 但 scope 与实际条目必须一致，否则 CLI 的范围说明就是错的。
    scope = syn.get("scope") or {}
    if not scope:
        err("缺少 scope 范围声明，main.py --scope 将无内容可打印")
    else:
        declared = scope.get("syndrome_count")
        if declared != len(syn["syndromes"]):
            err(f"scope.syndrome_count={declared} 与实际证型数 {len(syn['syndromes'])} 不符")
        if set(scope.get("syndrome_ids") or []) != syndrome_ids:
            err(f"scope.syndrome_ids 与实际证型 id 不一致：{sorted(syndrome_ids)}")
        if scope.get("source_count") != len(scope.get("sources") or []):
            err("scope.source_count 与 sources 长度不符")

    # ---- 2b. v0.2 溯源结构 ----
    docs = syn.get("documents") or {}
    manual = "本项目补充"
    if not docs:
        err("缺少 documents 文档注册表（v0.2 结构）")
    if scope.get("document_ids") is not None:
        if set(scope["document_ids"]) != set(docs):
            err(f"scope.document_ids 与 documents 不一致：{sorted(docs)}")

    def check_src(src: str, where: str) -> None:
        if not src:
            err(f"{where}: 缺少 src，无法溯源")
        elif src != manual and src not in docs:
            err(f"{where}: src「{src}」不在 documents 注册表中")

    for s in syn["syndromes"]:
        where = f"{s['id']} {s['name']}"
        if not s.get("diseases"):
            err(f"{where}: 缺少 diseases，无法判断该证型适用哪些病种")
        for src in s.get("sources") or []:
            if src.get("doc") not in docs:
                err(f"{where}: sources.doc「{src.get('doc')}」不在注册表中")
            if not src.get("syndrome_clause"):
                err(f"{where}: sources 缺少 syndrome_clause")
        for kind in ("primary", "secondary"):
            for item in s[kind]:
                check_src(item.get("src", ""), f"{where}.{kind}{item['no']}")
        for which in ("color", "coating"):
            check_src(s["tongue"][which].get("src", ""), f"{where}.tongue.{which}")
        check_src(s["pulse"].get("src", ""), f"{where}.pulse")
        for f in s["formulas"]:
            check_src(f.get("src", ""), f"{where} 方剂「{f['name']}」")

    for item in syn.get("lifestyle") or []:
        check_src(item.get("src", ""), f"lifestyle {item.get('no')}")
    for item in syn.get("red_flags") or []:
        check_src(item.get("src", ""), f"red_flag {item.get('id')}")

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
