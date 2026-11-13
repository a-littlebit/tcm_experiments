"""构建 L1 标准症状层。

设计原则
--------
1. L1 是「面向前端点选与多模态映射」的原子症状表，不是古籍词表。
2. L1 -> L2 是单向的：L1 供人用，L2 供检索时做同义扩展。
3. L2 别名存在污染（如 便溏 -> 腹泻痢疾 id 4720），因此 `l2_ids` 只收录
   语义等价的项，错配项记入 `l2_conflict`，绝不进入 id 列表。
4. 舌象原子的 `recognition_cap` 描述「当前舌象模型对该项的可识别能力」，
   由 etl/derive_caps.py 依模型评估结果覆写，本脚本只写初始值。

运行
----
    uv run python etl/build_l1.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYMPTOMS_L2 = ROOT / "data" / "symptoms.json"
OUT = ROOT / "knowledge" / "l1_symptoms.json"

# ---------------------------------------------------------------------------
# L1 定义
# axis: 问诊 / 舌象 / 脉象
# cap : 舌象原子对当前模型的识别可及度。1.0 可识别；0.5 弱；0.0 不可识别。
#       当前值基于队友的 15 标签模型（见 docs/.../tongue-label-mapping.md）。
# ---------------------------------------------------------------------------
L1: list[dict] = [
    # ---------------- 问诊 · 脘腹 ----------------
    dict(
        id="L1-S001", name="胃脘痞满", axis="问诊", category="脘腹",
        definition="胃脘部痞塞胀闷，按之柔软不痛。",
        colloquial=["胃里堵得慌", "心口下面闷得慌", "胃里发闷", "胃部胀闷", "痞闷", "胃脘痞闷"],
        l2=["痞满", "脘闷", "胸膈痞闷", "腹中虚满", "脘腹痞满", "心下痞"],
        l2_reject=["脘腹痞满"],  # 解析为「脘腹胀满」(1739)，已归 L1-S002，避免重复挂载
        note="指南中「胃脘痞满」「胃脘痞闷」「脘腹痞满」均归入此项；「胃脘胀满」另立 L1-S002，"
             "因指南在肝胃不和证中单用「胃脘胀满」，二者临床有别（痞为无形，胀为有形）。",
    ),
    dict(
        id="L1-S002", name="胃脘胀满", axis="问诊", category="脘腹",
        definition="胃脘部胀大满闷，甚则外见胀形。",
        colloquial=["胃胀", "肚子胀", "吃一点就胀", "胃部胀大", "饱胀", "食后饱胀", "食后胀满", "腹部胀满不适"],
        l2=["脘腹胀满", "胀满", "腹满", "胸腹胀满", "胃脘胀"],
        note="肝胃不和证主症。",
    ),
    dict(
        id="L1-S003", name="胃脘疼痛", axis="问诊", category="脘腹",
        definition="胃脘部疼痛，性质不限。",
        colloquial=["胃疼", "胃痛", "心口窝疼", "胃部疼痛", "胀痛", "胃脘胀痛", "灼痛", "烧灼痛", "胃脘灼痛", "胃脘灼热疼痛", "烧得疼"],
        l2=["胃脘疼痛", "胃痛", "胃脘痛", "心下痛", "胃疼"],
    ),
    dict(
        id="L1-S004", name="胃脘隐痛", axis="问诊", category="脘腹",
        definition="胃脘部隐隐作痛，绵绵不休，喜按。",
        colloquial=["胃隐隐作痛", "胃部隐隐疼", "隐隐地疼"],
        l2=["隐痛", "绵绵作痛", "胃脘隐痛"],
        note="脾胃虚寒证主症。与 L1-S003 为包含关系，命中隐痛时二者可同时置位。",
    ),
    dict(
        id="L1-S005", name="喜温喜按", axis="问诊", category="脘腹",
        definition="胃脘部得温、得按则舒。",
        colloquial=["捂一捂舒服", "按着舒服点", "喝热水能缓解", "热敷好受些"],
        l2=["喜温喜按", "喜按", "喜温", "得温则减", "按之则舒"],
        patterns=[r"(捂|按|揉|热敷|喝热水|喝热的|暖).{0,4}(舒服|好受|缓解|减轻|能好)"],
        note="脾胃虚寒证主症，是与其他证型的关键鉴别点。",
    ),
    dict(
        id="L1-S006", name="遇冷加重", axis="问诊", category="脘腹",
        definition="症状遇寒冷或进冷食后加重。",
        colloquial=["受凉就加重", "吃凉的更难受", "天冷时更明显"],
        l2=["遇冷加重", "遇寒加重", "得寒则甚"],
        patterns=[r"(遇冷|受凉|着凉|吃凉|吃冷|喝凉|天冷|受寒|受风).{0,6}(加重|更.{0,2}(难受|明显|厉害)|就犯|犯病)"],
        note="寒热错杂证主症的修饰条件。按指南计项口径，与痞满/疼痛同属一个编号项，不单独计分。",
    ),
    dict(
        id="L1-S007", name="两胁胀满", axis="问诊", category="脘腹",
        definition="两侧胁肋部胀满不舒。",
        colloquial=["两边肋骨下面胀", "胁肋发胀", "两侧肚子胀", "两胁胀", "两肋胀", "胁胀", "胁肋胀痛", "胁肋胀满", "胸胁痞满胀痛", "胸胁胀闷"],
        l2=["两胁胀满", "胁胀", "胸胁胀满", "胁下胀满"],
        l2_reject=["胁胀"],  # 解析为「胁腹痛」(5329)，属疼痛而非胀满
        note="肝胃不和证主症。",
    ),

    # ---------------- 问诊 · 饮食 ----------------
    dict(
        id="L1-S008", name="纳呆", axis="问诊", category="饮食",
        definition="食欲减退，不思饮食，进食量减少。",
        colloquial=["不想吃饭", "吃不下", "吃不下饭", "没胃口", "吃得比以前少", "没食欲", "不想吃东西", "不欲饮食", "不思饮食", "不欲食", "吃饭不香", "吃饭没味", "食不知味"],
        l2=["纳呆", "纳差", "食欲不振", "食少", "少食", "不食", "厌食",
            "饮食减少", "不思饮食", "饮食不香", "口淡无味"],
        note="指南「食少或纳呆」为同一编号项，合并为一项。",
    ),
    dict(
        id="L1-S009", name="嘈杂", axis="问诊", category="饮食",
        definition="胃中空虚、似饥非饥、似痛非痛、莫可名状。",
        colloquial=["胃里烧得慌又不是烧心", "胃里空落落难受", "胃里说不出的难受"],
        l2=["嘈杂", "胃中嘈杂", "心嘈"],
        note="寒热错杂证次症。需与「烧心/反酸」区分，后者不属于本项。",
    ),
    dict(
        id="L1-S010", name="嗳气", axis="问诊", category="饮食",
        definition="胃中气体上逆，经口排出，声长而缓。",
        colloquial=["打嗝", "打饱嗝", "总往上返气", "嗳气频繁"],
        l2=["嗳气", "噫气", "嗳气频作", "噫气吞酸"],
    ),
    dict(
        id="L1-S011", name="恶心", axis="问诊", category="饮食",
        definition="胃中不适，欲吐不吐。",
        colloquial=["想吐但吐不出来", "犯恶心", "胃里翻腾"],
        l2=["恶心", "恶心欲吐", "泛恶"],
    ),
    dict(
        id="L1-S012", name="呕吐", axis="问诊", category="饮食",
        definition="胃内容物上逆经口而出。",
        colloquial=["吐了", "呕吐", "吃完就吐"],
        l2=["呕吐", "恶心呕吐", "呕逆", "呕吐不止"],
    ),
    dict(
        id="L1-S013", name="泛吐清水", axis="问诊", category="饮食",
        definition="口中泛吐清稀涎水，无明显食物。",
        colloquial=["吐清水", "嘴里冒清口水", "反清水"],
        l2=["泛吐清水", "呕吐清水", "吐清水", "泛清水"],
        note="脾胃虚寒证次症。L2 无独立项，检索扩展词仍可用于 BM25。",
    ),

    # ---------------- 问诊 · 二便 ----------------
    dict(
        id="L1-S014", name="便溏", axis="问诊", category="二便",
        definition="大便稀软不成形，或便次增多而质稀。",
        colloquial=["大便不成形", "大便稀", "拉稀", "大便软烂", "不成条", "大便不成条", "大便比较稀", "大便黏滞", "溏滞", "大便黏腻不爽"],
        l2=["便溏", "大便溏", "溏泄", "大便稀", "便下溏薄"],
        l2_reject=["便溏"],   # 解析为「腹泻痢疾」(4720)，二者不可等同
        l2_conflict="L2 中「便溏」被错误归为「腹泻痢疾」(id 4720)。便溏指大便稀软不成形，"
                    "泄泻痢疾为病名，二者不可等同，故不收录该 id。",
        note="指南中出现在寒热错杂、脾虚气滞、脾胃虚寒三证次症，是本平台最高频症状之一。",
    ),
    dict(
        id="L1-S015", name="小便短黄", axis="问诊", category="二便",
        definition="尿量减少、颜色深黄。",
        colloquial=["尿少又黄", "小便黄", "尿色深", "小便短赤", "小便短黄"],
        l2=["小便短黄", "尿短黄", "尿黄", "小便黄赤"],
    ),

    # ---------------- 问诊 · 口腔 ----------------
    dict(
        id="L1-S016", name="口干", axis="问诊", category="口腔",
        definition="自觉口中干燥。",
        colloquial=["嘴干", "口渴", "嘴里发干"],
        l2=["口干", "口渴", "口燥", "咽干口燥"],
        note="与 L1-S018「口干不欲饮」为包含关系：后者是前者的子类型，判定时需先问饮水意愿。",
    ),
    dict(
        id="L1-S017", name="口苦", axis="问诊", category="口腔",
        definition="自觉口中味苦。",
        colloquial=["嘴里苦", "口里发苦", "嘴里发苦", "嘴苦", "早上起来口苦"],
        l2=["口苦", "口苦咽干"],
    ),
    dict(
        id="L1-S018", name="口干不欲饮", axis="问诊", category="口腔",
        definition="口干但不欲饮水，或饮水不多。",
        colloquial=["嘴干但不想喝水", "口干不想喝", "含着水不想咽", "嘴里黏", "口黏", "口干不想喝水", "不想喝水"],
        l2=["口干不欲饮", "口干不喜饮", "口腻不渴", "口渴不欲饮"],
        note="脾胃湿热证次症，是与单纯燥热鉴别的关键。命中本项时应在结果中标明与「口干」的区别。",
    ),

    # ---------------- 问诊 · 情志与全身 ----------------
    dict(
        id="L1-S019", name="心烦", axis="问诊", category="情志",
        definition="心中烦热、情绪不宁。",
        colloquial=["心里烦", "烦躁", "静不下来", "容易急躁"],
        l2=["心烦", "烦躁", "心烦易怒", "心躁"],
    ),
    dict(
        id="L1-S020", name="善叹息", axis="问诊", category="情志",
        definition="频频叹气，长吁短叹以觉舒。",
        colloquial=["总叹气", "爱叹气", "老是叹气", "长叹气", "总想叹气", "不自觉叹气"],
        l2=["善太息", "善叹息", "太息", "喜叹息"],
        note="肝胃不和证次症。",
    ),
    dict(
        id="L1-S021", name="情志不畅加重", axis="问诊", category="情志",
        definition="症状每因情绪不畅而发作或加重。",
        colloquial=["生气后更明显", "心情不好就犯", "压力大时加重", "一着急就难受", "情志不畅", "情绪不畅", "心情不好", "发作与情绪变化有关", "和情绪有关", "情绪变化有关"],
        l2=["情志不畅", "情志不遂", "恼怒加重", "气恼则甚"],
        patterns=[r"(生气|发火|情绪|心情|情志|着急|压力|吵架|烦心).{0,6}(加重|更.{0,2}(明显|难受|厉害)|就犯|犯病)"],
        note="肝胃不和证次症的修饰条件，按指南计项口径与主症同项，不单独计分但用于证型加权。",
    ),
    dict(
        id="L1-S022", name="疲乏", axis="问诊", category="全身",
        definition="精神疲倦、肢体乏力。",
        colloquial=["没力气", "浑身乏力", "容易累", "精神差", "精神困倦", "困倦"],
        l2=["疲乏", "乏力", "神疲", "倦怠", "四肢倦怠", "精神倦怠", "体倦乏力"],
    ),
    dict(
        id="L1-S023", name="手足不温", axis="问诊", category="全身",
        definition="手足温度偏低，触之发凉。",
        colloquial=["手脚凉", "手脚冰凉", "手脚不暖和", "四肢不温", "形寒肢冷"],
        l2=["手足不温", "四肢不温", "手足厥冷"],
        l2_reject=["手足不温", "四肢不温"],  # 分别解析为「四肢厥冷」(467)、「手脚逆冷」(746)
        l2_conflict="L2「四肢厥冷」(id 467) 程度远重于手足不温（厥冷指冷过肘膝），"
                    "「四肢不温」亦被归入「手脚逆冷」(id 746)。二者均不作等价项收录，"
                    "仅在文本扩展时保留该词。",
        note="脾胃虚寒证次症。",
    ),
    dict(
        id="L1-S024", name="肠鸣", axis="问诊", category="脘腹",
        definition="腹中漉漉有声。",
        colloquial=["肚子咕咕叫", "肚子里响", "肠子响"],
        l2=["肠鸣", "腹中雷鸣", "肠鸣漉漉"],
        note="寒热错杂证次症。",
    ),

    dict(
        id="L1-S025", name="反酸", axis="问诊", category="饮食",
        definition="胃中酸水上泛至咽或口腔。",
        colloquial=["反酸", "泛酸", "烧心", "吐酸水", "胃酸往上返"],
        l2=["吞酸", "吐酸", "嗳气吞酸", "噫气吞酸", "呕吐酸水"],
        note="慢性胃炎共识「肝胃郁热证」次症。与 L1-S009 嘈杂不同：嘈杂是胃中不适感，本项是酸水上泛。",
    ),
    dict(
        id="L1-S026", name="大便干结", axis="问诊", category="二便",
        definition="大便干燥坚硬，排出困难。",
        colloquial=["大便干", "便秘", "排便困难", "羊屎便", "大便硬", "几天一次大便"],
        l2=["大便干结", "大便秘结", "大便干燥", "便硬", "燥屎"],
        note="慢性胃炎共识「胃阴不足证」次症。L2 中「便秘」是病名，此处只作口径参考。",
    ),
    dict(
        id="L1-S027", name="口臭", axis="问诊", category="口腔",
        definition="口中秽浊之气，他人可闻。",
        colloquial=["口臭", "口气重", "嘴里有味", "嘴臭"],
        l2=["口臭", "口气秽浊", "口中秽气"],
        note="慢性胃炎共识「脾胃湿热证」次症。",
    ),
    dict(
        id="L1-S028", name="身体困重", axis="问诊", category="全身",
        definition="肢体沉重、倦怠乏力，活动不爽。",
        colloquial=["身上沉", "身体沉重", "身子发沉", "四肢困重", "懒得动"],
        l2=["身重", "身体困重", "四肢困重", "肢体沉重", "困倦"],
        note="慢性胃炎共识「脾胃湿热证」主症。与 L1-S022 疲乏的区别：困重强调「沉」，疲乏强调「无力」。",
    ),
    dict(
        id="L1-S029", name="餐后加重", axis="问诊", category="脘腹",
        definition="进食后症状加重。",
        colloquial=["吃完就胀", "饭后更难受", "吃一点就胀", "饭后加重"],
        l2=["食后尤甚", "食入胀满", "得食则胀", "餐后加重"],
        patterns=[r"(吃|食|餐|饭).{0,4}(后|完).{0,6}(加重|更.{0,2}(胀|难受|明显)|就胀|不舒服)"],
        note="慢性胃炎共识「脾胃气虚证」主症之一，是区别于其他虚证的特征性表现。",
    ),
    dict(
        id="L1-S030", name="饥不欲食", axis="问诊", category="饮食",
        definition="有饥饿感但不想进食，或进食不多。",
        colloquial=["饿但不想吃", "有饥饿感没胃口", "饿了也不想吃", "想吃又吃不下", "饥不欲食", "似饥而不欲食", "饥而不欲食"],
        l2=["饥不欲食", "似饥不欲食", "饥不能食", "嘈杂不食"],
        note="慢性胃炎共识「胃阴不足证」次症，是胃阴虚的典型表现。",
    ),
    dict(
        id="L1-S031", name="刺痛", axis="问诊", category="脘腹",
        definition="疼痛如针刺，痛处固定。",
        colloquial=["针扎一样疼", "刺痛", "像针扎", "扎着疼", "痛如针刺", "痛有定处", "痛处固定"],
        l2=["刺痛", "痛如针刺", "痛有定处", "痛处固定"],
        note="慢性胃炎共识「胃络瘀阻证」次症。与 L1-S004 隐痛、L1-S003 一般疼痛互斥性强。",
    ),

    dict(
        id="L1-S032", name="烧心", axis="问诊", category="脘腹",
        definition="胸骨后烧灼感，常伴反流。",
        colloquial=["烧心", "心口烧得慌", "胸口发烧", "胸骨后烧灼"],
        l2=["烧心", "心中烧灼", "胸中烧灼"],
        note="GERD 共识肝胃郁热证、胆火上逆证、胃阴不足证的主症。与 L1-S025 反酸不同：烧心是烧灼感，反酸是酸水上泛，二者常并存但可分离。",
    ),
    dict(
        id="L1-S033", name="胸骨后灼痛", axis="问诊", category="脘腹",
        definition="胸骨后灼热疼痛。",
        colloquial=["胸骨后烧着疼", "胸口灼痛", "胸骨后灼痛"],
        l2=["胸骨后灼痛", "胸中灼痛"],
        note="GERD 共识肝胃郁热证次症。",
    ),
    dict(
        id="L1-S034", name="胸骨后疼痛", axis="问诊", category="脘腹",
        definition="胸骨后疼痛不适，性质不限。",
        colloquial=["胸骨后疼", "胸口正中疼", "胸骨后不适"],
        l2=["胸骨后疼痛", "胸骨后痛", "胸中痛"],
        note="GERD 共识胸阳不振证主症。",
    ),
    dict(
        id="L1-S035", name="胸骨后梗阻感", axis="问诊", category="脘腹",
        definition="胸骨后梗阻、堵塞不通的感觉，进食时不甚明显。",
        colloquial=["胸口堵着", "胸骨后发堵", "胸口有东西堵着"],
        l2=["胸骨后梗阻", "胸中梗阻", "胸膈阻塞"],
        note="GERD 共识胸阳不振证主症。与 L1-S038 吞咽困难不同：本项是持续梗阻感，后者是进食时咽下困难。",
    ),
    dict(
        id="L1-S036", name="咽部异物感", axis="问诊", category="口腔",
        definition="咽喉部如有物梗，咯之不出、咽之不下。",
        colloquial=["嗓子有东西堵着", "喉咙像有痰卡着", "咽部异物感", "梅核气", "咽喉不适如有痰梗", "咽喉不适", "喉中如有痰梗"],
        l2=["咽中异物感", "咽中如有物梗", "喉中痰梗", "梅核气"],
        note="GERD 共识气郁痰阻证主症。",
    ),
    dict(
        id="L1-S037", name="胸闷", axis="问诊", category="脘腹",
        definition="胸部痞闷不舒。",
        colloquial=["胸口闷", "胸闷", "胸里发闷", "胸膺不适"],
        l2=["胸闷", "胸中窒闷", "胸膺不适", "胸膈满闷"],
        note="GERD 共识气郁痰阻证主症「胸膺不适」、脾虚湿热证次症「胸闷不舒」。",
    ),
    dict(
        id="L1-S038", name="吞咽困难", axis="问诊", category="饮食",
        definition="进食时咽下困难或梗阻。",
        colloquial=["咽不下去", "吃东西噎", "吞咽困难", "下咽不顺"],
        l2=["吞咽困难", "吞咽不利", "噎膈", "食入梗阻"],
        note="GERD 共识气郁痰阻证次症；同时是红旗症状 RF-03 的关键词，命中时应优先触发红旗。",
    ),
    dict(
        id="L1-S039", name="声音嘶哑", axis="问诊", category="口腔",
        definition="声音沙哑、发声不畅。",
        colloquial=["嗓子哑", "声音沙哑", "说话没声"],
        l2=["声音嘶哑", "声嘶", "音哑"],
        note="GERD 共识气郁痰阻证次症（反流性咽喉炎表现）。",
    ),
    dict(
        id="L1-S040", name="夜间呛咳", axis="问诊", category="饮食",
        definition="夜间睡眠中因反流呛咳。",
        colloquial=["半夜呛咳", "夜里咳嗽呛醒", "躺下就咳"],
        l2=["夜间呛咳", "夜卧呛咳", "反流性咳嗽"],
        note="GERD 共识气郁痰阻证次症（食管外表现）。",
    ),
    dict(
        id="L1-S041", name="易怒", axis="问诊", category="情志",
        definition="容易发怒、情绪易激惹。",
        colloquial=["容易发火", "脾气急", "易怒", "一点就着"],
        l2=["易怒", "急躁易怒", "性急易怒"],
        note="GERD 共识肝胃郁热证次症。与 L1-S019 心烦不同：心烦是内心烦乱，易怒是情绪外显。",
    ),
    dict(
        id="L1-S042", name="易饥", axis="问诊", category="饮食",
        definition="容易饥饿，食后不久即感饥饿。",
        colloquial=["很容易饿", "吃完一会就饿", "老觉得饿"],
        l2=["易饥", "善饥", "多食易饥"],
        note="GERD 共识肝胃郁热证、胆火上逆证次症，提示胃热。",
    ),
    dict(
        id="L1-S043", name="气逆上冲", axis="问诊", category="脘腹",
        definition="自觉有气自下向上冲逆。",
        colloquial=["有气往上顶", "气往上冲", "感觉气从肚子往上窜", "气向上冲逆", "气上冲逆"],
        l2=["气上冲", "气逆上冲", "奔豚气", "气从少腹上冲"],
        note="GERD 共识胸阳不振证次症。",
    ),
    dict(
        id="L1-S044", name="畏寒", axis="问诊", category="全身",
        definition="怕冷，得温则舒。",
        colloquial=["怕冷", "特别怕冷", "畏寒", "比别人穿得多", "形寒肢冷"],
        l2=["畏寒", "恶寒", "畏寒冷"],
        note="GERD 共识胸阳不振证次症「怕冷」。与 L1-S023 手足不温不同：畏寒是全身怕冷，手足不温限于四肢。",
    ),
    dict(
        id="L1-S045", name="失眠", axis="问诊", category="情志",
        definition="入睡困难、易醒或早醒。",
        colloquial=["睡不着", "失眠", "睡不好", "容易醒"],
        l2=["失眠", "不寐", "少寐", "难以入睡"],
        note="GERD 共识胆火上逆证次症「心烦失眠」。",
    ),
    dict(
        id="L1-S046", name="胸背痛", axis="问诊", category="脘腹",
        definition="胸部疼痛牵及背部。",
        colloquial=["胸背都疼", "前胸后背疼", "胸痛连背"],
        l2=["胸背痛", "胸痛彻背", "胸背疼痛"],
        note="GERD 共识胆火上逆证次症。",
    ),

    dict(
        id="L1-S047", name="泄泻", axis="问诊", category="二便",
        definition="排便次数增多，粪质稀薄甚至如水样。",
        colloquial=["拉肚子", "腹泻", "一天拉好几次", "水样便", "拉稀水"],
        l2=["泄泻", "下利", "水泻", "濡泻", "飧泄"],
        patterns=[r"(一天|每日|每天).{0,3}(拉|解|排便|大便).{0,3}(\d+|几|好几|多)?.{0,2}次"],
        note="IBS 共识的核心主症。**与 L1-S014 便溏必须区分**：便溏是粪质稀软不成形、次数不一定增多；泄泻是次数增多 + 稀薄。混用会直接判错脾虚气滞（便溏）与肝郁脾虚（泄泻）。",
    ),
    dict(
        id="L1-S048", name="黎明泄泻", axis="问诊", category="二便",
        definition="黎明前脐腹作痛，肠鸣即泻，泻后则安。",
        colloquial=["五更泻", "天亮前拉肚子", "早上四五点拉肚子", "黎明拉肚子"],
        l2=["五更泻", "晨泄", "肾泄", "黎明泄泻", "鸡鸣泻"],
        note="脾肾阳虚证的特征性表现。",
    ),
    dict(
        id="L1-S049", name="排便困难", axis="问诊", category="二便",
        definition="有便意但排出困难，或排便费力、时间延长。",
        colloquial=["排便费劲", "想拉拉不出来", "大便排不出", "排便困难", "蹲很久"],
        l2=["排便困难", "排便费力", "大便难", "努责难下"],
        note="IBS-C 诸证的主症。与 L1-S026 大便干结不同：本项强调「排出困难」，粪质可干可不干。",
    ),
    dict(
        id="L1-S050", name="腹痛", axis="问诊", category="脘腹",
        definition="胃脘以下、耻骨以上的腹部疼痛。",
        colloquial=["肚子疼", "腹痛", "小肚子疼", "脐周疼", "少腹疼痛", "按之胀痛", "腹胀腹痛"],
        l2=["腹痛", "腹中痛", "绕脐痛", "少腹痛"],
        note="IBS 的核心主症（腹痛与排便相关）。**与 L1-S003 胃脘疼痛区分**：本项在胃脘以下。患者说「肚子疼」默认归本项。",
    ),
    dict(
        id="L1-S051", name="腹中冷痛", axis="问诊", category="脘腹",
        definition="腹部冷痛，得温则减。",
        colloquial=["肚子发凉地疼", "腹部冷痛", "肚子凉痛"],
        l2=["腹中冷痛", "冷痛", "腹部冷痛"],
        note="脾肾阳虚证主症。",
    ),
    dict(
        id="L1-S052", name="腰膝酸软", axis="问诊", category="全身",
        definition="腰部和膝部酸软无力。",
        colloquial=["腰酸腿软", "腰膝酸软", "腰没劲", "腰酸"],
        l2=["腰膝酸软", "腰酸腿软", "腰膝无力"],
        note="脾肾阳虚证次症。",
    ),
    dict(
        id="L1-S053", name="小便清长", axis="问诊", category="二便",
        definition="小便清稀而量多。",
        colloquial=["小便清长", "尿多清", "小便多"],
        l2=["小便清长", "小便清", "溺清长"],
        note="脾肾阳虚证次症。",
    ),
    dict(
        id="L1-S054", name="肛门下坠", axis="问诊", category="二便",
        definition="肛门重坠、下坠感。",
        colloquial=["肛门坠", "肛门下坠", "总想拉拉不出"],
        l2=["肛门下坠", "肛坠", "后重"],
        note="IBS-M 寒热错杂证次症。与「里急后重」相近但后者伴便意急迫。",
    ),
    dict(
        id="L1-S055", name="腹泻便秘交替", axis="问诊", category="二便",
        definition="腹泻与便秘交替出现。",
        colloquial=["一会拉一会便秘", "腹泻便秘交替", "便秘拉肚子交替"],
        l2=["腹泻便秘交作", "泄泻便秘交替", "大便时干时稀"],
        note="IBS-M（混合型）的标志性表现。",
    ),
    dict(
        id="L1-S056", name="努挣汗出短气", axis="问诊", category="二便",
        definition="用力排便则汗出、气短。",
        colloquial=["一使劲就出汗", "排便用劲就喘", "解大便费力出汗", "用力努挣则汗出短气", "努挣汗出短气"],
        l2=["努挣汗出短气", "用力则汗出短气", "努责汗出"],
        note="肺脾气虚证主症。",
    ),

    dict(
        id="L1-S057", name="泻后痛减", axis="问诊", category="二便",
        definition="腹痛欲泻，排便后腹痛缓解。",
        colloquial=["拉完就不疼了", "泻后痛减", "腹痛即泻", "一疼就想拉，拉完就好"],
        l2=["腹痛即泻，泻后痛减", "泻后痛减", "痛泻"],
        note="IBS-D 肝郁脾虚证主症。与单纯腹痛、单纯泄泻都不同，是二者的时序关系。",
    ),
    dict(
        id="L1-S058", name="泻下急迫", axis="问诊", category="二便",
        definition="排便急迫、难以忍耐。",
        colloquial=["一有便意就得马上跑厕所", "泻下急迫", "憋不住", "来得特别急"],
        l2=["泻下急迫", "暴注下迫", "里急后重"],
        note="IBS-D 大肠湿热证主症。",
    ),
    dict(
        id="L1-S059", name="排便不爽", axis="问诊", category="二便",
        definition="排便不畅、排不尽或涩滞难下。",
        colloquial=["拉不痛快", "排便不爽", "总感觉没拉干净", "大便黏马桶"],
        l2=["排便不爽", "泻而不爽", "大便不爽", "排便不尽感"],
        note="IBS-D 大肠湿热证主症「泻而不爽」、IBS-M 寒热错杂证次症。",
    ),
    dict(
        id="L1-S060", name="肛门灼热", axis="问诊", category="二便",
        definition="排便时肛门灼热感。",
        colloquial=["肛门烧得慌", "肛门灼热", "拉完屁股火辣辣"],
        l2=["肛门灼热", "肛门热"],
        note="IBS-D 大肠湿热证主症。",
    ),
    dict(
        id="L1-S061", name="大便臭秽", axis="问诊", category="二便",
        definition="粪便气味酸腐臭秽。",
        colloquial=["大便特别臭", "大便臭秽", "粪便味重"],
        l2=["大便臭秽", "粪色黄褐而臭", "泻下臭秽"],
        note="IBS-D 大肠湿热证主症。",
    ),
    dict(
        id="L1-S062", name="口黏", axis="问诊", category="口腔",
        definition="口中黏腻不爽。",
        colloquial=["嘴里发黏", "口黏", "嘴里黏糊糊"],
        l2=["口黏", "口甘", "口中黏腻"],
        note="IBS-D 大肠湿热证次症「口干口黏」。与 L1-S016 口干（缺津）不同：口黏是湿象。",
    ),
    dict(
        id="L1-S063", name="潮热盗汗", axis="问诊", category="全身",
        definition="午后或夜间发热、睡中出汗。",
        colloquial=["一阵阵发热", "夜里出汗", "潮热盗汗", "睡着出汗"],
        l2=["潮热盗汗", "五心烦热", "骨蒸潮热"],
        note="IBS-C 阴虚肠燥证次症。",
    ),
    dict(
        id="L1-S064", name="形体消瘦", axis="问诊", category="全身",
        definition="体重明显下降、形体消瘦。",
        colloquial=["瘦了", "消瘦", "人瘦了一圈", "体重掉得厉害"],
        l2=["形体消瘦", "消瘦", "羸瘦"],
        note="IBS-C 阴虚肠燥证次症。注意：与红旗 RF-02「不明原因消瘦」共用关键词，命中时红旗优先中断。",
    ),
    dict(
        id="L1-S065", name="面色㿠白", axis="问诊", category="全身",
        definition="面色苍白无华。",
        colloquial=["脸色白", "面色苍白", "脸上没血色"],
        l2=["面色㿠白", "面色白", "面白无华"],
        note="IBS-C 脾肾阳虚证、肺脾气虚证次症。",
    ),
    dict(
        id="L1-S066", name="羊屎状便", axis="问诊", category="二便",
        definition="大便干硬呈颗粒状如羊屎。",
        colloquial=["羊屎蛋", "一粒粒的", "羊屎状便", "大便像羊粪"],
        l2=["大便如羊屎", "燥屎如栗", "便硬如羊矢"],
        note="IBS-C 阴虚肠燥证主症，是重度肠燥的特征。",
    ),
    dict(
        id="L1-S067", name="完谷不化", axis="问诊", category="二便",
        definition="粪便中夹有不消化的食物残渣。",
        colloquial=["大便里有没消化的东西", "完谷不化", "吃什么拉什么", "大便或有不消化食物", "大便里有不消化食物"],
        l2=["完谷不化", "大便夹有不消化食物", "飧泄"],
        note="IBS-D 脾肾阳虚证次症。",
    ),
    dict(
        id="L1-S068", name="腹胀", axis="问诊", category="脘腹",
        definition="腹部（不限于胃脘）胀满不适。",
        colloquial=["肚子胀气", "腹胀", "整个肚子胀", "小腹胀", "脘腹不舒", "腹部胀满不适"],
        l2=["腹胀", "腹满", "腹部胀满"],
        note="IBS 多证型共有。与 L1-S002 胃脘胀满区分：本项在脐腹/全腹，后者在上腹胃脘。",
    ),
    dict(
        id="L1-S069", name="少气懒言", axis="问诊", category="全身",
        definition="气短、语声低微、懒于言语。",
        colloquial=["懒得说话", "说话没劲", "少气懒言", "气短", "肢倦懒言"],
        l2=["少气懒言", "气短", "语声低微"],
        note="IBS-C 肺脾气虚证次症。与 L1-S022 疲乏（全身无力）区分：本项侧重气短与言语。",
    ),

    # ---------------- 舌象 · 舌色 ----------------
    dict(
        id="L1-T001", name="舌淡红", axis="舌象", category="舌色",
        definition="舌质颜色淡红润泽，为正常舌色。",
        colloquial=["舌色正常", "舌头淡红"],
        l2=["舌淡红"],
        cap=0.0,
        cap_basis="当前 15 标签模型无此项（仅 1 张「正常」样本），不可识别；"
                  "百度舌象集可提供 1,270 张，重训后可升至 1.0。",
    ),
    dict(
        id="L1-T002", name="舌淡", axis="舌象", category="舌色",
        definition="舌质颜色较正常浅淡。",
        colloquial=["舌头发白", "舌色淡"],
        l2=["舌淡", "舌质淡"],
        cap=1.0,
        cap_basis="模型以「舌淡白」标注，经队友确认等同于舌淡，全权重计入。",
        note="L1 层面合并「舌淡」与「舌淡白」，但保留 sub_label 以便对接模型原始标签。",
        sub_labels=["舌淡白"],
    ),
    dict(
        id="L1-T003", name="舌红", axis="舌象", category="舌色",
        definition="舌质颜色鲜红。",
        colloquial=["舌头红"],
        l2=["舌红", "舌质红"],
        cap=1.0,
        cap_basis="模型可从「舌红苔黄厚腻」「舌红苔厚腻」展开获得。",
    ),
    dict(
        id="L1-T004", name="舌绛", axis="舌象", category="舌色",
        definition="舌质深红，较红舌更深。",
        colloquial=["舌头深红"],
        l2=["舌绛", "舌色绛"],
        cap=0.0,
        cap_basis="当前模型无此项。",
    ),
    dict(
        id="L1-T005", name="舌青紫", axis="舌象", category="舌色",
        definition="舌质青紫或紫暗。",
        colloquial=["舌头发紫", "舌头青紫"],
        l2=["舌紫暗", "舌色紫绛", "舌青", "紫舌"],
        cap=0.0,
        cap_basis="模型标签「紫舌苔」经确认实指舌质紫，但该项与其余标签批次互斥且仅 280 张，"
                  "暂按 0 计，待重训后评估。",
        note="模型原始标签名「紫舌苔」命名有误，实为舌质紫。",
    ),
    dict(
        id="L1-T006", name="舌尖边红", axis="舌象", category="舌色",
        definition="舌尖或舌边局部偏红。",
        colloquial=["舌尖发红", "舌头边缘红"],
        l2=["舌赤", "舌尖红"],
        l2_reject=["舌赤"],  # 解析为「舌红」(2410)，与 L1-T003 重复；舌尖边红为局部红
        cap=0.5,
        cap_basis="在六类公开集来源中为「舌红」的派生标签（共现 100%），与舌红共线；"
                  "在原子批次中为独立标注。综合按弱可及计。",
    ),

    # ---------------- 舌象 · 舌形 ----------------
    dict(
        id="L1-T007", name="齿痕", axis="舌象", category="舌形",
        definition="舌体边缘见牙齿压迫的痕迹。",
        colloquial=["舌头有齿印", "舌头边有牙印"],
        l2=["齿痕", "齿痕舌", "舌边齿痕"],
        cap=1.0,
        cap_basis="模型有独立标签，2,202 张（38.2%）。",
        note="L2 完全缺失此项，检索扩展需依赖 BM25 文本匹配。",
    ),
    dict(
        id="L1-T008", name="舌裂纹", axis="舌象", category="舌形",
        definition="舌面见裂纹。",
        colloquial=["舌头有裂纹", "舌面裂开"],
        l2=["裂纹舌"],
        cap=1.0,
        cap_basis="模型有独立标签，3,174 张（55.1%）。",
    ),
    dict(
        id="L1-T009", name="瘀点", axis="舌象", category="舌形",
        definition="舌面见点状瘀血斑点。",
        colloquial=["舌头上小红点紫点"],
        l2=["舌赤瘀斑"],
        cap=1.0,
        cap_basis="模型有独立标签，1,807 张（31.4%）。",
        note="L2 只有「瘀斑」（片状），无「瘀点」（点状）。二者在中医舌诊中分列，不互为等价。",
    ),
    dict(
        id="L1-T010", name="瘀斑", axis="舌象", category="舌形",
        definition="舌面见片状瘀血斑块。",
        colloquial=["舌头上有紫斑"],
        l2=["边有瘀斑", "舌赤瘀斑"],
        cap=1.0,
        cap_basis="模型有独立标签，360 张（6.2%）。",
    ),
    dict(
        id="L1-T011", name="胖大舌", axis="舌象", category="舌形",
        definition="舌体较正常胖大，甚则满口。",
        colloquial=["舌头胖大", "舌头胀满口"],
        l2=["舌肿胀", "舌胖大"],
        cap=0.0,
        cap_basis="当前模型仅在文件名括号中出现 2 张，不足以支撑识别。",
    ),
    dict(
        id="L1-T012", name="点刺", axis="舌象", category="舌形",
        definition="舌面见星点或芒刺。",
        colloquial=["舌头上有小刺", "舌面有红点突起"],
        l2=["舌黄中夹现黑点"],
        cap=0.0,
        cap_basis="当前模型仅在文件名括号中出现 10 张。",
    ),

    # ---------------- 舌象 · 苔色 ----------------
    dict(
        id="L1-T013", name="苔白", axis="舌象", category="苔色",
        definition="舌苔呈白色。",
        colloquial=["舌苔白", "苔白", "苔薄白"],
        l2=["舌苔白", "白苔"],
        cap=0.5,
        cap_basis="模型仅以「舌白苔厚腻」携带苔白信息，且必与厚、腻同时出现；"
                  "单独的「苔白而薄」不可识别，故按弱可及计。",
    ),
    dict(
        id="L1-T014", name="苔黄", axis="舌象", category="苔色",
        definition="舌苔呈黄色。",
        colloquial=["舌苔发黄", "苔黄", "苔黄厚腻", "舌苔黄腻"],
        l2=["舌苔黄", "黄苔"],
        cap=1.0,
        cap_basis="模型有独立标签「苔黄」614 张，为 15 个标签中唯一可直接命中 L2 的项。",
    ),
    dict(
        id="L1-T015", name="苔灰黑", axis="舌象", category="苔色",
        definition="舌苔呈灰或黑色。",
        colloquial=["舌苔发黑", "舌苔发灰"],
        l2=["舌苔焦黑", "舌苔黧黑", "舌黑"],
        cap=1.0,
        cap_basis="模型有独立标签「黑舌苔」336 张；但该批为单标签分类批，跨批次投票不可比。",
        note="GB/T 40665.1-2021 将灰苔与黑苔分列，当前模型与百度集均合并为一项。",
    ),

    # ---------------- 舌象 · 苔质 ----------------
    dict(
        id="L1-T016", name="苔薄", axis="舌象", category="苔质",
        definition="舌苔薄，透过苔可隐隐见到舌体。",
        colloquial=["舌苔薄", "苔薄", "苔薄白", "苔薄白而润"],
        l2=["舌苔薄", "薄苔", "苔薄"],
        cap=0.0,
        cap_basis="当前 15 标签模型全套无「薄」类，完全不可识别；"
                  "百度舌象集提供 765 张，重训后应升至 1.0。",
    ),
    dict(
        id="L1-T017", name="苔厚", axis="舌象", category="苔质",
        definition="舌苔厚，不能透过苔见到舌体。",
        colloquial=["舌苔厚", "苔厚", "舌苔厚腻", "苔厚腻", "厚腻", "苔黄厚腻"],
        l2=["舌苔白厚", "厚苔", "苔厚", "厚腻", "苔厚腻", "苔黄厚腻"],
        cap=1.0,
        cap_basis="模型有独立标签「苔厚」3,929 张（68.2%），为最高频项。",
    ),
    dict(
        id="L1-T018", name="苔腻", axis="舌象", category="苔质",
        definition="舌苔致密、颗粒细腻、揩之不去。",
        colloquial=["舌苔腻", "舌苔黏糊", "苔腻", "舌苔黄腻", "舌苔厚腻", "苔厚腻", "厚腻", "苔黄厚腻"],
        l2=["舌苔腻", "舌苔白腻", "舌苔黄腻", "腻苔", "苔腻", "厚腻", "苔厚腻", "苔黄厚腻"],
        cap=1.0,
        cap_basis="模型仅以复合标签携带（舌红苔黄厚腻/舌红苔厚腻/舌白苔厚腻），无独立「腻」标签，"
                  "故只能在与厚苔同时出现时可及，单独「腻而不厚」不可识别。",
        note="cap 取 1.0 指「可从复合标签展开得到」，但适用条件受限，详见 cap_note。",
    ),
    dict(
        id="L1-T019", name="苔剥落", axis="舌象", category="苔质",
        definition="舌苔部分或全部剥落，剥处见舌质。",
        colloquial=["舌苔一块块掉", "有的地方没舌苔"],
        l2=["舌苔剥落", "剥苔"],
        cap=0.0,
        cap_basis="当前 15 标签模型无此项；百度集有 160 张（文件名括注）。",
    ),
    dict(
        id="L1-T020", name="苔滑", axis="舌象", category="苔质",
        definition="舌面津液过多，望之湿滑。",
        colloquial=["舌头水滑", "舌面湿漉漉"],
        l2=["舌苔白滑"],
        cap=0.0,
        cap_basis="当前模型无此项；百度集仅 4 张标「苔润」，不足。",
    ),
    dict(
        id="L1-T021", name="苔燥", axis="舌象", category="苔质",
        definition="舌面津液不足，望之干燥。",
        colloquial=["舌头干", "舌面发干"],
        l2=["舌干燥", "舌黄糙腻而燥"],
        cap=0.0,
        cap_basis="当前模型无此项；百度集仅 2 张标「苔燥」。",
    ),
    dict(
        id="L1-T022", name="地图舌", axis="舌象", category="苔质",
        definition="舌苔不规则剥落，边缘突起，状如地图。",
        colloquial=["舌头像地图"],
        l2=["地图舌"],
        cap=1.0,
        cap_basis="模型有独立标签「地图舌苔」64 张，但为单标签批，跨批次不可比。",
    ),

    # ---------------- 脉象 ----------------
    dict(
        id="L1-P001", name="脉弦", axis="脉象", category="脉形",
        definition="脉端直以长，如按琴弦。",
        colloquial=["脉弦", "脉弦细滑", "脉细弦", "脉弦滑", "脉弦细"],
        l2=["脉弦"],
        cap=1.0, cap_basis="脉判据为单脉，可由脉象仪映射；具体 cap 待脉象模块评估后由 derive_caps 覆写。",
    ),
    dict(
        id="L1-P002", name="脉细", axis="脉象", category="脉形",
        definition="脉细如线，应指明显。",
        colloquial=["脉细", "脉细弦", "脉弦细滑", "脉细弱", "脉细数"],
        l2=["脉细"],
        cap=1.0, cap_basis="同上，待脉象模块评估确认。",
    ),
    dict(
        id="L1-P003", name="脉滑", axis="脉象", category="脉形",
        definition="脉往来流利，应指圆滑。",
        colloquial=["脉滑", "脉弦细滑", "脉弦滑", "脉滑数"],
        l2=["脉滑"],
        cap=1.0, cap_basis="同上，待脉象模块评估确认。",
    ),
    dict(
        id="L1-P004", name="脉弱", axis="脉象", category="脉势",
        definition="脉来无力，按之柔细而沉。",
        colloquial=["脉弱", "脉细弱", "脉虚弱"],
        l2=["脉弱", "脉虚"],
        cap=1.0, cap_basis="同上，待脉象模块评估确认。",
    ),
]


def load_l2_index() -> dict[str, dict]:
    """name/alias -> {id, name, prefix}。同名冲突时以规范名优先。"""
    raw = json.loads(SYMPTOMS_L2.read_text(encoding="utf-8"))
    by_name: dict[str, dict] = {}
    by_alias: dict[str, dict] = {}
    for cat in raw:
        for item in cat["value"]:
            rec = {"id": item["id"], "name": item["name"], "prefix": cat["prefix"]}
            by_name.setdefault(item["name"], rec)
            for alias in item["aliases"]:
                by_alias.setdefault(alias, rec)
    merged: dict[str, dict] = {}
    merged.update(by_alias)
    merged.update(by_name)  # 规范名覆盖别名
    return merged


def build() -> tuple[list[dict], list[str]]:
    index = load_l2_index()
    out: list[dict] = []
    warnings: list[str] = []

    for spec in L1:
        resolved: list[dict] = []
        seen: set[int] = set()
        for term in spec.get("l2", []):
            rec = index.get(term)
            if rec is None:
                warnings.append(f"{spec['id']} {spec['name']}: L2 未收录 '{term}'（仅作检索扩展词）")
                continue
            if rec["id"] in seen:
                continue
            seen.add(rec["id"])
            resolved.append({"id": rec["id"], "name": rec["name"], "term": term})

        # 显式拒绝表：术语虽在 L2 中有条目，但解析出的概念与 L1 不等价
        rejected_terms = set(spec.get("l2_reject", []))
        keep = [r for r in resolved if r["term"] not in rejected_terms]
        rejected = [r for r in resolved if r["term"] in rejected_terms]
        renamed = [
            {"term": r["term"], "l2_name": r["name"], "l2_id": r["id"]}
            for r in keep if r["term"] != r["name"]
        ]

        entry = {
            "id": spec["id"],
            "name": spec["name"],
            "axis": spec["axis"],
            "category": spec["category"],
            "definition": spec["definition"],
            "colloquial": spec["colloquial"],
            "l2_expansions": spec["l2"],
            "l2_ids": [r["id"] for r in keep],
            "l2_matches": keep,
        }
        if renamed:
            entry["l2_renamed"] = renamed
        if rejected:
            entry["l2_rejected"] = [
                {"id": r["id"], "name": r["name"], "term": r["term"]} for r in rejected
            ]
        if spec.get("l2_conflict"):
            entry["l2_conflict"] = spec["l2_conflict"]
        if spec.get("patterns"):
            entry["patterns"] = spec["patterns"]
        if spec.get("note"):
            entry["note"] = spec["note"]
        if spec.get("sub_labels"):
            entry["sub_labels"] = spec["sub_labels"]
        if spec["axis"] == "舌象":
            entry["recognition_cap"] = spec["cap"]
            entry["cap_basis"] = spec["cap_basis"]
        if spec["axis"] == "脉象":
            entry["recognition_cap"] = spec["cap"]
            entry["cap_basis"] = spec["cap_basis"]

        out.append(entry)

    return out, warnings


def main() -> None:
    symptoms, warnings = build()
    payload = {
        "version": "0.1.0",
        "generated_by": "etl/build_l1.py",
        "scope": "功能性消化不良（FD）5 个证型的全部判据项 + 舌象模型全量标签",
        "sources": [
            "《国际中医临床实践指南 功能性消化不良》WFCMS，5.2/6/8 章",
            "GB/T 40665.1-2021《中医四诊操作规范 第1部分：望诊》5.2.13",
            "data/symptoms.json（L2 古籍表述层，5,007 条，仅作检索扩展）",
        ],
        "axis_legend": {
            "问诊": "患者自述或点选",
            "舌象": "舌象模型输出，含 recognition_cap",
            "脉象": "脉象仪输出，含 recognition_cap",
        },
        "recognition_cap_legend": {
            "1.0": "当前模型可稳定识别",
            "0.5": "弱可及（派生标签或适用条件受限）",
            "0.0": "当前模型不可识别",
        },
        "notes": [
            "recognition_cap 由 etl/derive_caps.py 依模型评估结果覆写，勿手工长期维护。",
            "l2_ids 只收录语义等价的 L2 项；错配项记入 l2_rejected 或 l2_conflict。",
            "l2_expansions 含未在 L2 中出现的词，仅用于 BM25 查询扩展。",
        ],
        "counts": {
            "total": len(symptoms),
            "问诊": sum(1 for s in symptoms if s["axis"] == "问诊"),
            "舌象": sum(1 for s in symptoms if s["axis"] == "舌象"),
            "脉象": sum(1 for s in symptoms if s["axis"] == "脉象"),
        },
        "symptoms": symptoms,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"写入 {OUT.relative_to(ROOT)}")
    print(f"  L1 症状 {len(symptoms)} 条：{payload['counts']}")
    if warnings:
        print(f"  警告 {len(warnings)} 条：")
        for w in warnings:
            print("   -", w)


if __name__ == "__main__":
    main()
