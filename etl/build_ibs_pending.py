"""生成《肠易激综合征中医诊疗专家共识(2024)》的待合并数据。

原文：中华中医药学会脾胃病分会. 中医杂志, 2024, 65(18): 1948-1956.
      DOI 10.13288/j.11-2166/r.2024.18.017

10 个证型条目，分属 IBS-D（4）、IBS-C（5）、IBS-M（1）。
判据规则与本项目其他共识一致：主症 2 项 + 次症 2 项 + 参考舌脉。

两个需要显式决策的地方（写入 generated 文件的 decisions 字段）：
1. 脾肾阳虚证在 IBS-D 与 IBS-C 各出现一次，判据相同而主方相反
   （止泻的附子理中丸合四神丸 vs 通便的济川煎）。
   这里拆成两个条目，避免同一证型同时推荐止泻与通便方。
   这不是「同名不合并」，而是同一病种不同亚型导致治法相反，属安全考虑。
2. IBS-M 寒热错杂证与现有 S-01 同名，按方案 B 并入。

运行
----
    uv run python etl/build_ibs_pending.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "knowledge" / "pending" / "ibs2024.json"
DOC = "IBS-2024"


def item(no: int, text: str, *atoms: str, group: str | None = None, note: str = "") -> dict:
    alts = ([{"group": group}] if group else []) + [{"atom": a} for a in atoms]
    out = {"no": no, "text": text, "src": DOC, "alternatives": alts}
    if note:
        out["note"] = note
    return out


def tongue(color_text, color_atoms, coat_text, coat_atoms, raw,
           shape_text="", shape_atoms=(), optional=False, match="all", note="") -> dict:
    t = {
        "raw": raw,
        "color": {"text": color_text, "atoms": list(color_atoms), "src": DOC},
        "coating": {"text": coat_text, "atoms": list(coat_atoms), "match": match, "src": DOC},
    }
    if shape_atoms:
        t["shape"] = {"text": shape_text, "atoms": list(shape_atoms),
                      "optional": optional, "src": DOC}
    if note:
        t["note"] = note
    return t


def pulse(text, atoms, match="all") -> dict:
    return {"raw": "", "text": text, "atoms": list(atoms), "match": match, "src": DOC}


def formula(name, herbs, dose, mods=None, patent=None) -> dict:
    return {
        "name": name, "type": "汤剂", "src": DOC,
        "composition": herbs, "composition_dose": dose,
        "modifications": mods or [], "patent_medicines": patent or [],
        "enabled": True, "data_status": "complete",
    }


SPECS = [
    # ---------------- IBS-D ----------------
    dict(
        id="IBS-01", name="肝郁脾虚证", subtype="IBS-D",
        treatment="抑肝扶脾",
        primary=[
            item(1, "腹痛即泻，泻后痛减", "L1-S047", "L1-S050", "L1-S057"),
            item(2, "发作与情绪变化有关", "L1-S021"),
        ],
        secondary=[
            item(1, "胸胁胀闷", "L1-S007"),
            item(2, "嗳气食少", "L1-S010", "L1-S008"),
            item(3, "身倦乏力", "L1-S022"),
        ],
        tongue=tongue("舌淡胖或有齿痕", ["L1-T002"], "苔薄白",
                      ["L1-T016", "L1-T013"], "舌淡胖或有齿痕，苔薄白",
                      "或有齿痕", ["L1-T007"], optional=True),
        pulse=pulse("脉弦", ["L1-P001"]),
        formula=formula("痛泻要方", ["麸炒白术", "白芍", "防风", "陈皮"],
                        "麸炒白术9~12g，白芍12~15g，防风6~9g，陈皮6~9g",
                        [
                            {"when": "肝郁气滞，胸胁脘腹痛甚", "when_atoms": ["L1-S007", "L1-S050"],
                             "add": ["北柴胡", "延胡索", "香附"]},
                            {"when": "脾虚明显，神疲食少", "when_atoms": ["L1-S022", "L1-S008"],
                             "add": ["黄芪", "党参", "茯苓"]},
                            {"when": "久泻不止", "when_atoms": ["L1-S047"],
                             "add": ["乌梅", "五倍子", "诃子"]},
                        ],
                        ["痛泻宁颗粒", "气滞胃痛颗粒", "气滞胃痛片"]),
    ),
    dict(
        id="IBS-02", name="脾虚湿盛证", subtype="IBS-D",
        treatment="健脾化湿",
        primary=[
            item(1, "餐后大便溏泻", "L1-S014", "L1-S029"),
            item(2, "腹痛肠鸣", "L1-S050", "L1-S024"),
        ],
        secondary=[
            item(1, "劳累或受凉后发作或加重", "L1-S006"),
            item(2, "神疲倦怠", "L1-S022"),
            item(3, "纳差", "L1-S008"),
        ],
        tongue=tongue("舌淡边有齿痕", ["L1-T002"], "苔白腻",
                      ["L1-T013", "L1-T018"], "舌淡边有齿痕，苔白腻",
                      "边有齿痕", ["L1-T007"], optional=True),
        pulse=pulse("脉虚弱", ["L1-P004"]),
        formula=formula("参苓白术散",
                        ["党参", "麸炒白术", "茯苓", "莲子肉", "薏苡仁", "砂仁", "桔梗", "白扁豆", "山药", "炙甘草"],
                        "党参12~15g，麸炒白术9~12g，茯苓12~15g，莲子肉6~9g，薏苡仁12~15g，砂仁3~6g(后下)，桔梗3~6g，白扁豆12~15g，山药15~30g，炙甘草6~9g",
                        [
                            {"when": "腹中冷痛，手足不温", "when_atoms": ["L1-S051", "L1-S023"],
                             "add": ["吴茱萸", "肉桂"]},
                            {"when": "湿邪偏重，肠鸣腹满、小便不利", "when_atoms": ["L1-S024", "L1-S068"],
                             "add": ["泽泻", "猪苓"]},
                            {"when": "脾气虚衰，少气懒言、神疲乏力", "when_atoms": ["L1-S069", "L1-S022"],
                             "add": ["黄芪"]},
                        ],
                        ["人参健脾片", "人参健脾丸", "参苓白术颗粒"]),
    ),
    dict(
        id="IBS-03", name="脾肾阳虚证（泄泻型）", subtype="IBS-D",
        treatment="温补脾肾",
        primary=[
            item(1, "黎明前脐腹作痛，肠鸣即泻", "L1-S048", "L1-S050", "L1-S024"),
            item(2, "腹部冷痛，得温痛减", "L1-S051", "L1-S005"),
        ],
        secondary=[
            item(1, "腰膝酸软", "L1-S052"),
            item(2, "大便或有不消化食物", "L1-S067"),
            item(3, "形寒肢冷", "L1-S044", "L1-S023"),
        ],
        tongue=tongue("舌淡胖", ["L1-T002"], "苔白滑",
                      ["L1-T013", "L1-T020"], "舌淡胖，苔白滑",
                      "舌淡胖", ["L1-T011"], optional=True),
        pulse=pulse("脉沉弱", ["L1-P004"]),
        formula=formula("附子理中丸合四神丸",
                        ["炮附片", "党参", "麸炒白术", "干姜", "五味子", "补骨脂", "肉豆蔻", "吴茱萸", "炙甘草"],
                        "炮附片6~9g(先煎)，党参12~15g，麸炒白术9~12g，干姜6~9g，五味子3~6g，补骨脂6~9g，肉豆蔻6~9g，吴茱萸3g，炙甘草6~9g",
                        [
                            {"when": "肾阳虚衰明显", "when_atoms": ["L1-S052"], "add": ["淫羊藿", "肉桂"]},
                            {"when": "内寒腹痛", "when_atoms": ["L1-S051"], "add": ["花椒", "小茴香"]},
                            {"when": "中气下陷，久泻不止", "when_atoms": ["L1-S047"], "add": ["黄芪"]},
                        ],
                        ["四神丸", "固本益肠片"]),
        note="与 IBS-08 脾肾阳虚证（便秘型）同为脾肾阳虚，但主方相反（止泻 vs 通便），故拆为两个条目。",
    ),
    dict(
        id="IBS-04", name="大肠湿热证", subtype="IBS-D",
        treatment="清热利湿",
        primary=[
            item(1, "腹痛即泻，泻下急迫或泻而不爽", "L1-S050", "L1-S047", "L1-S058", "L1-S059"),
            item(2, "大便气味臭秽，肛门灼热", "L1-S061", "L1-S060"),
        ],
        secondary=[
            item(1, "脘腹不舒", "L1-S068"),
            item(2, "烦热口渴或渴不欲饮", "L1-S016", "L1-S018"),
            item(3, "口干口黏", "L1-S016", "L1-S062"),
        ],
        tongue=tongue("舌红", ["L1-T003"], "苔黄腻",
                      ["L1-T014", "L1-T018"], "舌红，苔黄腻"),
        pulse=pulse("脉濡数或滑数", ["L1-P003"]),
        formula=formula("葛根芩连汤", ["葛根", "黄芩", "黄连", "炙甘草"],
                        "葛根12~15g，黄芩6~9g，黄连3g，炙甘草6~9g",
                        [
                            {"when": "伴口苦", "when_atoms": ["L1-S017"], "add": ["龙胆", "栀子"]},
                            {"when": "口干口渴", "when_atoms": ["L1-S016"], "add": ["天花粉", "麦冬", "乌梅"]},
                            {"when": "夹食滞，脘腹胀满", "when_atoms": ["L1-S068"], "add": ["炒山楂", "炒神曲", "炒麦芽"]},
                        ],
                        ["葛根芩连丸", "香连片", "枫蓼肠胃康颗粒"]),
    ),
    # ---------------- IBS-C ----------------
    dict(
        id="IBS-05", name="肝郁气滞证", subtype="IBS-C",
        treatment="疏肝理气，行气导滞",
        primary=[
            item(1, "大便干结，或不甚干结，欲便而不得出", "L1-S026", "L1-S049"),
            item(2, "胸胁痞满胀痛", "L1-S007", "L1-S037"),
        ],
        secondary=[
            item(1, "肠鸣矢气", "L1-S024"),
            item(2, "嗳气频作", "L1-S010"),
            item(3, "情绪不畅时症状明显", "L1-S021"),
        ],
        tongue=tongue("舌质淡", ["L1-T002"], "苔薄白",
                      ["L1-T016", "L1-T013"], "舌质淡，苔薄白"),
        pulse=pulse("脉弦", ["L1-P001"]),
        formula=formula("六磨汤", ["沉香", "木香", "槟榔", "乌药", "枳实", "生大黄"],
                        "沉香3g(后下)，木香6g，槟榔9g，乌药6~9g，枳实6~9g，生大黄6~9g(后下)",
                        [
                            {"when": "腹痛胀甚", "when_atoms": ["L1-S050", "L1-S068"], "add": ["北柴胡", "厚朴"]},
                            {"when": "气郁化火，舌红苔黄", "when_atoms": ["L1-T003"], "add": ["栀子", "郁金", "牡丹皮"]},
                            {"when": "精神抑郁、情绪不宁", "when_atoms": ["L1-S021"], "add": ["合欢皮", "北柴胡", "白芍"]},
                        ],
                        ["四磨汤口服液"]),
    ),
    dict(
        id="IBS-06", name="大肠燥热证", subtype="IBS-C",
        treatment="清肠泄热，润肠通便",
        primary=[
            item(1, "大便干结，数日一行", "L1-S026"),
            item(2, "腹胀腹痛，按之明显", "L1-S068", "L1-S050"),
        ],
        secondary=[
            item(1, "口干口臭", "L1-S016", "L1-S027"),
            item(2, "面红心烦", "L1-S019"),
            item(3, "小便短赤", "L1-S015"),
        ],
        tongue=tongue("舌质红", ["L1-T003"], "苔黄少津", ["L1-T014"],
                      "舌质红，苔黄少津", note="「少津」无独立 L1 原子，仅以苔黄计"),
        pulse=pulse("脉滑数", ["L1-P003"]),
        formula=formula("麻子仁丸", ["火麻仁", "白芍", "枳实", "生大黄", "厚朴", "苦杏仁", "白蜜"],
                        "火麻仁12~15g，白芍12~15g，枳实6~9g，生大黄6~9g(后下)，厚朴6~9g，苦杏仁6~9g，白蜜适量",
                        [
                            {"when": "大便干结坚硬", "when_atoms": ["L1-S066"], "add": ["芒硝"]},
                            {"when": "津伤明显，口干舌燥", "when_atoms": ["L1-S016"], "add": ["北沙参", "麦冬", "生地黄"]},
                            {"when": "郁怒伤肝，心烦失眠", "when_atoms": ["L1-S019", "L1-S045"], "add": ["牡丹皮", "瓜蒌", "决明子"]},
                        ],
                        ["麻仁润肠丸", "六味能消胶囊", "清肠通便胶囊"]),
    ),
    dict(
        id="IBS-07", name="阴虚肠燥证", subtype="IBS-C",
        treatment="滋阴泻热，润肠通便",
        primary=[
            item(1, "大便硬结难下，如羊屎状", "L1-S026", "L1-S066"),
            item(2, "少腹疼痛或按之胀痛", "L1-S050", "L1-S068"),
        ],
        secondary=[
            item(1, "口干", "L1-S016"),
            item(2, "形体消瘦", "L1-S064"),
            item(3, "潮热盗汗", "L1-S063"),
        ],
        tongue=tongue("舌红", ["L1-T003"], "少苔", ["L1-T019"],
                      "舌红少苔", note="「少苔」借用 L1-T019 苔剥落近似，非严格对应"),
        pulse=pulse("脉细数", ["L1-P002"]),
        formula=formula("增液汤", ["麦冬", "生地黄", "玄参"],
                        "麦冬9~12g，生地黄12~15g，玄参12~15g",
                        [
                            {"when": "口干面红、心烦盗汗", "when_atoms": ["L1-S063"], "add": ["知母", "天冬"]},
                            {"when": "胃阴不足，口渴纳减", "when_atoms": ["L1-S016", "L1-S008"], "add": ["石斛", "玉竹"]},
                            {"when": "便秘干结如羊屎状", "when_atoms": ["L1-S066"], "add": ["火麻仁", "瓜蒌仁"]},
                        ],
                        ["滋阴润肠口服液"]),
        caution="次症「形体消瘦」与红旗 RF-02 共用关键词，命中时红旗中断优先。",
    ),
    dict(
        id="IBS-08", name="脾肾阳虚证（便秘型）", subtype="IBS-C",
        treatment="温肾润肠通便",
        primary=[
            item(1, "大便干或不干，排出困难", "L1-S049", "L1-S026"),
            item(2, "腹中冷痛，得热则减", "L1-S051", "L1-S005"),
        ],
        secondary=[
            item(1, "小便清长或不利", "L1-S053"),
            item(2, "四肢不温", "L1-S023"),
            item(3, "面色㿠白", "L1-S065"),
        ],
        tongue=tongue("舌淡", ["L1-T002"], "苔白", ["L1-T013"], "舌淡苔白"),
        pulse=pulse("脉沉迟", ["L1-P004"]),
        formula=formula("济川煎", ["当归", "牛膝", "肉苁蓉", "泽泻", "升麻", "枳壳"],
                        "当归9~12g，牛膝6~9g，肉苁蓉6~9g，泽泻3~6g，升麻3~6g，枳壳6~9g",
                        [
                            {"when": "神疲纳差", "when_atoms": ["L1-S022", "L1-S008"], "add": ["黄芪", "党参"]},
                            {"when": "腹中冷痛、排出不畅", "when_atoms": ["L1-S051", "L1-S049"], "add": ["肉桂", "白芍"]},
                        ],
                        ["芪蓉润肠口服液"]),
        note="与 IBS-03 同为脾肾阳虚，但主方是通便的济川煎，故拆为两个条目。",
    ),
    dict(
        id="IBS-09", name="肺脾气虚证", subtype="IBS-C",
        treatment="补气润肠通便",
        primary=[
            item(1, "大便干或不干，虽有便意，但排便困难", "L1-S026", "L1-S049"),
            item(2, "用力努挣则汗出短气", "L1-S056"),
        ],
        secondary=[
            item(1, "面白神疲", "L1-S065", "L1-S022"),
            item(2, "肢倦懒言", "L1-S069"),
            item(3, "便后乏力", "L1-S022"),
        ],
        tongue=tongue("舌淡", ["L1-T002"], "苔白", ["L1-T013"], "舌淡苔白"),
        pulse=pulse("脉弱", ["L1-P004"]),
        formula=formula("黄芪汤", ["黄芪", "陈皮", "火麻仁", "白蜜"],
                        "黄芪15~30g，陈皮6~9g，火麻仁12~15g，白蜜适量",
                        [
                            {"when": "气虚明显", "when_atoms": ["L1-S069"], "add": ["党参", "麸炒白术"]},
                            {"when": "排便困难、腹部坠胀", "when_atoms": ["L1-S049", "L1-S068"], "add": ["升麻", "北柴胡", "党参"]},
                            {"when": "脘闷纳少", "when_atoms": ["L1-S008"], "add": ["炒麦芽", "炒山楂", "枳壳"]},
                        ],
                        ["补中益气颗粒"]),
    ),
    # ---------------- IBS-M ----------------
    dict(
        id="IBS-10", name="寒热错杂证", subtype="IBS-M", fold_into="S-01",
        treatment="平调寒热，益气温中",
        primary=[
            item(1, "腹痛伴排便，腹泻便秘交作", "L1-S050", "L1-S055"),
            item(2, "便前腹痛，便后减轻", "L1-S050", "L1-S057"),
            item(3, "腹胀或肠鸣", "L1-S068", "L1-S024"),
        ],
        secondary=[
            item(1, "口苦或口臭", "L1-S017", "L1-S027"),
            item(2, "肛门下坠", "L1-S054"),
            item(3, "排便不爽", "L1-S059"),
        ],
        tongue=tongue("舌暗红", [], "苔白腻", ["L1-T013", "L1-T018"],
                      "舌暗红，苔白腻", note="「舌暗红」无独立 L1 原子，舌色项不参与打分"),
        pulse=pulse("脉弦细或弦滑", ["L1-P001", "L1-P002", "L1-P003"], match="any"),
        formula=formula("乌梅丸",
                        ["乌梅", "细辛", "干姜", "黄连", "当归", "炮附片", "花椒", "桂枝", "党参", "黄柏"],
                        "乌梅6~12g，细辛3g，干姜6~9g，黄连3g，当归9~12g，炮附片6~9g(先煎)，花椒3~6g，桂枝6~9g，党参15~18g，黄柏6~9g",
                        [
                            {"when": "口苦", "when_atoms": ["L1-S017"], "add": ["龙胆", "栀子"]},
                            {"when": "便溏", "when_atoms": ["L1-S014"], "add": ["白扁豆", "苍术"]},
                            {"when": "排便困难、腹胀", "when_atoms": ["L1-S049", "L1-S068"], "add": ["木香", "枳实"]},
                        ],
                        ["乌梅丸"]),
        note="与 S-01 寒热错杂证同名，按方案 B 并入；本证病位在肠，与 FD 的中焦寒热错杂表现不同。",
    ),
]


def main() -> None:
    syndromes = []
    for spec in SPECS:
        f = spec["formula"]
        entry = {
            "id": spec["id"],
            "name": spec["name"],
            "subtype": spec["subtype"],
            "diseases": [{"name": "肠易激综合征", "doc": DOC}],
            "sources": [{"doc": DOC, "syndrome_clause": None, "treatment_clause": None}],
            "treatment_principle": spec["treatment"],
            "primary": spec["primary"],
            "secondary": spec["secondary"],
            "tongue": spec["tongue"],
            "pulse": spec["pulse"],
            "formulas": [f],
            "patent_medicines": f.get("patent_medicines", []),
        }
        if spec.get("fold_into"):
            entry["fold_into"] = spec["fold_into"]
        if spec.get("note"):
            entry["note"] = spec["note"]
        if spec.get("caution"):
            entry["caution"] = spec["caution"]
        syndromes.append(entry)

    payload = {
        "status": "pending_merge",
        "note": "《肠易激综合征中医诊疗专家共识(2024)》10 个证型条目完整摘录，v0.2 结构。IBS-M 寒热错杂并入 S-01，其余 9 个为新增。",
        "documents": {
            DOC: {
                "title": "肠易激综合征中医诊疗专家共识(2024)",
                "issuer": "中华中医药学会脾胃病分会",
                "source": "中医杂志, 2024, 65(18): 1948-1956, DOI 10.13288/j.11-2166/r.2024.18.017",
                "clauses": {"syndrome_diagnosis": "3.1-3.3", "treatment": "4.2.1-4.2.3"},
            }
        },
        "decisions": [
            "脾肾阳虚证在 IBS-D（止泻）与 IBS-C（通便）主方相反，拆为两个条目，避免同证同时推荐相反治法。",
            "IBS-M 寒热错杂证与 S-01 同名，按方案 B 并入，判据取并集。",
            "「泄泻」L1-S047 与「便溏」L1-S014 严格区分：前者是排便次数增多/水样便，后者仅是不成形。",
        ],
        "known_gaps": [
            "舌暗红、苔少津、少苔 无严格对应的 L1 舌象原子，相关项不参与打分或作近似映射，已在条目 note 中标注",
            "形体消瘦与红旗 RF-02 共用关键词，红旗中断优先",
        ],
        "syndromes": syndromes,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {OUT.relative_to(ROOT)}：{len(syndromes)} 个证型条目")


if __name__ == "__main__":
    main()
