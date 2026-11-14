"""生成证型—功效映射表（人工标注产物，脚本负责校验与落盘）。

标注原则（见 docs/superpowers/specs/2026-11-14-ancient-retrieval-index-design.md）：

- treatment 取自 syndromes.json 的 treatment_principle，不新造词
- manifestations 为该证型的**特异性症候**，人工标注；来源限三类：
  ① syndromes.json 判据原文  ② 权威文献所引经典原文
  ③ 库中已核实无误的指南方功效段。刻意避开跨证型泛词
- anchors 为库中真实存在的同类方名，用于语义/词面锚点；
  s_comp 的组成锚点来自 syndromes.json 的指南方权威组成，不取库中同名方
- 库中的「同名方功效段」一概不作为标签来源：实测 19 首里 11 首是同名异方

中医专业判断已检索权威资料核对，见产物 authority_notes 字段。
运行：uv run python etl/build_syndrome_map.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNDROMES = ROOT / "knowledge" / "syndromes.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"
OUT = ROOT / "knowledge" / "syndrome_function_map.json"

# 人工标注：23 个证型。
# manifestations 优先用古籍功效段里真实出现的措辞（心下痞满、不思饮食、肠鸣下利…），
# 因为要与古籍功效段做词面/语义匹配；并保留指南判据中的特异性复合症候。
# 泛词（腹痛、腹胀、口干、乏力…）一律不用。
MANUAL: dict[str, dict] = {
    "S-01": {
        "manifestations": ["心下痞满", "寒热互结", "干噫食臭", "肠鸣下利", "遇冷加重",
                           "腹泻便秘交作", "嘈杂", "肛门下坠", "排便不爽", "心下痞硬"],
        "anchors": ["半夏泻心汤", "生姜泻心汤", "甘草泻心汤", "黄连汤"],
    },
    "S-02": {
        "manifestations": ["脘腹胀痛", "呕吐痞闷", "不思饮食", "嗳气频作", "食后饱胀",
                           "气虚肿满", "消瘦倦怠", "胃脘痞闷", "大便溏薄"],
        "anchors": ["香砂六君子汤", "六君子汤", "异功散", "四君子汤"],
    },
    "S-03": {
        "manifestations": ["胁肋疼痛", "两胁胀满", "善叹息", "情志不畅", "嗳气频作",
                           "胃脘胀满", "每因情志不畅而发作或加重"],
        "anchors": ["柴胡疏肝散", "四逆散", "逍遥散"],
    },
    "S-04": {
        "manifestations": ["身体困重", "大便黏滞", "口干不欲饮", "苔黄厚腻", "脘腹痞满",
                           "小便短黄", "口臭", "精神困倦", "胸闷不饥"],
        "anchors": ["三仁汤", "柴胡达原饮", "二陈汤"],
    },
    "S-05": {
        "manifestations": ["胃脘隐痛", "喜温喜按", "泛吐清水", "手足不温", "遇冷加重",
                           "肠鸣腹痛", "饮食不入", "大便溏薄", "得温则减"],
        "anchors": ["附子理中汤", "理中丸", "理中汤", "附子理中丸"],
    },
    "S-06": {
        "manifestations": ["胃脘灼痛", "烧心", "两胁胀闷", "心烦易怒", "胸骨后灼痛",
                           "易饥", "嗳气吞酸", "大便干燥", "口苦咽干"],
        "anchors": ["化肝煎", "左金丸", "柴胡疏肝散"],
    },
    "S-07": {
        "manifestations": ["餐后加重", "疲倦乏力", "胃痛隐隐", "胃脘胀满", "不思饮食",
                           "四肢倦怠", "大便溏薄", "食少便溏"],
        "anchors": ["香砂六君子汤", "四君子汤", "六君子汤", "补中益气汤"],
    },
    "S-08": {
        "manifestations": ["胃脘灼热疼痛", "饥不欲食", "胃中嘈杂", "口干舌燥", "舌红少津",
                           "咽干口燥", "大便干结", "少苔"],
        "anchors": ["一贯煎", "沙参麦冬汤"],
    },
    "S-09": {
        "manifestations": ["痛有定处", "痛如针刺", "胃痛日久不愈", "刺痛", "舌暗红",
                           "瘀点瘀斑", "胃脘痞满"],
        "anchors": ["失笑散", "丹参饮", "血府逐瘀汤"],
    },
    "S-10": {
        "manifestations": ["口苦咽干", "烧心", "胁肋胀痛", "胸背痛", "心烦失眠",
                           "易饥", "苔黄腻", "嗳气反食"],
        "anchors": ["小柴胡汤", "温胆汤", "黄连温胆汤"],
    },
    "S-11": {
        "manifestations": ["咽中如有炙脔", "咽喉不适如有痰梗", "胸膺不适", "梅核气",
                           "咯不出咽不下", "吞咽困难", "声音嘶哑", "夜间呛咳", "中脘痞满"],
        "anchors": ["半夏厚朴汤", "四七汤"],
    },
    "S-12": {
        "manifestations": ["胸骨后疼痛", "胸骨后梗阻感", "气向上冲逆", "怕冷", "胃脘隐痛",
                           "大便不畅", "苔白", "胸背痛"],
        "anchors": ["枳实薤白桂枝汤", "小陷胸汤"],
    },
    "S-13": {
        "manifestations": ["泛吐清水", "嗳气", "胃脘隐痛", "胃痞胀满", "食欲不振",
                           "神疲乏力", "大便溏薄", "呕逆恶心"],
        "anchors": ["旋覆代赭汤", "六君子汤", "四君子汤"],
    },
    "S-14": {
        # 第一轮标注 top5 有 3 条无关（温中化痰/温中散寒方向相反）。
        # 补入库中真实存在、功效为「清热利湿，健脾和胃」的对证方作锚点。
        "manifestations": ["餐后反酸", "饱胀", "胃脘灼痛", "胸闷不舒", "不欲饮食",
                           "身倦乏力", "大便溏滞", "苔薄黄腻"],
        "anchors": ["黄连汤", "半夏泻心汤", "解毒清肠汤", "中满分消丸"],
    },
    "S-15": {
        "manifestations": ["腹痛即泻", "泻后痛减", "发作与情绪变化有关", "胸胁胀闷",
                           "嗳气食少", "身倦乏力", "肠鸣腹痛"],
        "anchors": ["痛泻要方", "逍遥散"],
    },
    "S-16": {
        "manifestations": ["餐后大便溏泻", "腹痛肠鸣", "劳累或受凉后发作或加重", "神疲倦怠",
                           "纳差", "苔白腻", "边有齿痕", "胸脘痞闷"],
        "anchors": ["参苓白术散", "四君子汤", "六君子汤"],
    },
    "S-17": {
        "manifestations": ["黎明泄泻", "五更泻", "腹中冷痛", "得温痛减", "腰膝酸软",
                           "完谷不化", "形寒肢冷", "肠鸣即泻"],
        "anchors": ["四神丸", "附子理中丸", "理中丸"],
    },
    "S-18": {
        "manifestations": ["腹痛即泻", "泻下急迫", "泻而不爽", "大便臭秽", "肛门灼热",
                           "烦热口渴", "口干口黏", "苔黄腻", "大便气味臭秽"],
        "anchors": ["白头翁汤", "黄芩汤"],
    },
    "S-19": {
        "manifestations": ["欲便而不得出", "胸胁痞满胀痛", "肠鸣矢气", "嗳气频作",
                           "情绪不畅时症状明显", "大便秘涩", "腹胀"],
        "anchors": ["六磨汤", "木香顺气丸"],
    },
    "S-20": {
        "manifestations": ["大便干结", "数日一行", "腹胀腹痛", "按之明显", "口干口臭",
                           "面红心烦", "小便短赤", "苔黄少津", "肠胃燥热"],
        "anchors": ["麻子仁丸", "麻仁润肠丸", "五仁润肠丸"],
    },
    "S-21": {
        # 第一轮标注 top5 零贴切：指南主方增液汤库中不存在，召回被温补/止泻方占据。
        # 补入库中真实存在的「滋阴泻热、增液润肠」类方作锚点。
        "manifestations": ["羊屎状便", "大便硬结难下", "少腹疼痛", "口干", "形体消瘦",
                           "潮热盗汗", "舌红少苔", "津液不足"],
        "anchors": ["增液承气汤", "润肠丸", "增液麻仁汤", "养血润肠煎"],
    },
    "S-22": {
        "manifestations": ["排出困难", "腹中冷痛", "得热则减", "小便清长", "四肢不温",
                           "面色㿠白", "腰膝酸软", "大便秘结"],
        "anchors": ["济川煎", "半硫丸"],
    },
    "S-23": {
        "manifestations": ["虽有便意，但排便困难", "用力努挣则汗出短气", "便后乏力",
                           "面白神疲", "肢倦懒言", "大便不干", "努挣汗出短气"],
        "anchors": ["补中益气汤", "四君子汤"],
    },
}

AUTHORITY_NOTES = [
    {
        "topic": "泻心汤类方（S-01、S-14）",
        "conclusion": "《伤寒论》半夏泻心汤、生姜泻心汤、甘草泻心汤「同体别名」，"
                      "均治寒热错杂之痞，组成仅一二味之差；黄连汤为半夏泻心汤加黄连、"
                      "黄芩易桂枝，治上热下寒腹痛欲呕。故可作同类方锚点。"
                      "「心下痞」「干噫食臭」「肠鸣下利」「心下痞硬」取自《伤寒论》原文。",
        "sources": [
            "广西中医药大学第一附属医院《读书心得-泻心汤》 https://www.gxzyy.com.cn/department_lgxgzs_zxdt/2020/7ax2Bzdy.html",
            "大医参考 半夏泻心汤「化裁方之间的鉴别」 https://s.dayi.org.cn/mip/s/prescriptions/901874.html",
            "广州中医药大学第一附属医院《弟子感悟六》 https://www.gztcm.com.cn/czx/dzyj/dzgw/1gbkblmrkam5l.shtml",
        ],
    },
    {
        "topic": "四君子汤类方（S-02、S-05、S-07、S-13、S-16、S-23）",
        "conclusion": "四君子汤→异功散(+陈皮)→六君子汤(+半夏)→香砂六君子汤(+木香砂仁)"
                      "为逐级化裁；理中丸→附子理中丸为温中加味；参苓白术散为四君子汤"
                      "加渗湿止泻药，主脾虚夹湿泄泻。库中「四君子汤：益气补肺，治肺损」"
                      "与《中国药典》「益气健脾，食少便溏」不符，判为同名异方，不采信。"
                      "「呕吐痞闷」「不思饮食」「气虚肿满」取自库中对证的香砂六君子汤功效段。",
        "sources": [
            "北京中医药大学学报《基于体-病-证的组方模式解析气虚体质相关方剂》 https://xb.bucm.edu.cn/",
            "科普中国（中华医学会内容资源） https://www.kepuchina.cn/article/articleinfo?ar_id=644699",
            "全国名老中医药专家传承工作室《气阴两虚的方剂分析》 http://www.zyqgzs.cn/news/128.html",
        ],
    },
    {
        "topic": "便秘五方鉴别（S-19~S-23）",
        "conclusion": "气滞秘→六磨汤、燥热秘→麻子仁丸、气虚秘→黄芪汤、"
                      "阴虚秘→增液汤/润肠丸、阳虚秘→济川煎，五方证型互不混淆。"
                      "库中「济川煎：血结成瘕」与《景岳全书》「温肾益精、润肠通便」"
                      "不符，判为同名异方，不采信。注意：葛根芩连汤、增液汤、黄芪汤、"
                      "连朴饮等指南主方库中不存在，其组成锚点取自 syndromes.json。",
        "sources": [
            "中华中医药学会《小儿便秘》辨证施治条目 https://www.cacm.org.cn/spskl/item/?item_id=10014",
            "腾讯医典 济川煎 / 黄芪汤 / 麻子仁丸（附《景岳全书》《金匮翼》《伤寒论》原文）",
        ],
    },
    {
        "topic": "同名异方的处置（全局）",
        "conclusion": "库中 19 首与指南同名的方，用药材归一表校正后仍有 11 首组成不一致"
                      "（四君子汤 0.14、黄连汤 0.14、附子理中汤 0.25、济川煎 0.20 等）。"
                      "因此：s_comp 只用 syndromes.json 的指南方组成；库中同名方的组成与"
                      "功效段均不作为标签来源；anchors 仅作语义/词面锚点。",
        "sources": ["本项目实测：etl/build_syndrome_map.py 的组成一致性检查"],
    },
]


def split_treatment(raw: str) -> list[str]:
    return [p.strip() for p in re.split(r"[，、；]", raw) if len(p.strip()) >= 2]


def main() -> None:
    syn_doc = json.loads(SYNDROMES.read_text(encoding="utf-8"))
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    names = {d["name"] for d in corpus}
    by_id = {s["id"]: s for s in syn_doc["syndromes"]}

    missing_ids = set(by_id) - set(MANUAL)
    extra_ids = set(MANUAL) - set(by_id)
    if missing_ids or extra_ids:
        raise SystemExit(f"标注与证型集不一致: 缺 {sorted(missing_ids)}, 多 {sorted(extra_ids)}")

    entries = []
    warnings: list[str] = []
    for sid, syn in by_id.items():
        spec = MANUAL[sid]
        anchors = []
        for name in spec["anchors"]:
            if name not in names:
                warnings.append(f"{sid}:「{name}」库中不存在，已剔除")
                continue
            anchors.append(name)
        if not anchors:
            warnings.append(f"{sid}: 无可用 anchors")
        man = [m for m in spec["manifestations"] if len(m) >= 2]
        entries.append({
            "syndrome_id": sid,
            "name": syn["name"],
            "treatment": split_treatment(syn["treatment_principle"]),
            "manifestations": man,
            "anchors": anchors,
            "exclude": [],
        })

    doc = {
        "version": "1.0",
        "source_note": "人工标注 23 行。treatment 取自 syndromes.json.treatment_principle；"
                       "manifestations 为该证型特异性症候，取自指南判据原文、权威文献所引"
                       "经典原文、或已核实无误的库中指南方功效段，刻意避开跨证型泛词；"
                       "anchors 为库中真实存在的同类方名，仅作语义/词面锚点。"
                       "古籍同义词另由 l1_symptoms.json 的 l2_expansions 自动扩展。"
                       "库中同名方的功效段一概不作为标签来源（见 authority_notes）。",
        "authority_notes": AUTHORITY_NOTES,
        "syndromes": entries,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"已写入 {OUT.relative_to(ROOT)}，{len(entries)} 个证型")
    print(f"治法 {sum(len(e['treatment']) for e in entries)} 词 / "
          f"症候 {sum(len(e['manifestations']) for e in entries)} 词 / "
          f"锚点 {sum(len(e['anchors']) for e in entries)} 个")
    print(f"校验告警 {len(warnings)} 条")
    for w in warnings:
        print("  ", w)


if __name__ == "__main__":
    main()
