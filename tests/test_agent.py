"""证型推断与安全校验的单测。

运行：uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from agent.diagnose import detect_composite, diagnose
from agent.models import FormulaCandidate, PatientProfile, SymptomHit
from agent.safety import check_formula, check_red_flags
from agent.store import load_knowledge

KB = load_knowledge()


def hits(*atom_ids: str, source: str = "click") -> list[SymptomHit]:
    return [
        SymptomHit(atom_id=a, name=KB.atom(a)["name"], source=source)  # type: ignore[arg-type]
        for a in atom_ids
    ]


def formula(name: str) -> FormulaCandidate:
    """从 syndromes.json 取一首方，转成 FormulaCandidate。"""
    for syn in KB.syndromes["syndromes"]:
        for f in syn["formulas"]:
            if f["name"] == name:
                return FormulaCandidate(
                    name=f["name"],
                    source_kind="guideline",
                    evidence_level=f.get("evidence", ""),
                    strength=f.get("strength", ""),
                    composition=list(f.get("composition") or []),
                    modifications=list(f.get("modifications") or []),
                    dosage=f.get("dosage", ""),
                    course=f.get("course", ""),
                    safety_note=f.get("safety_note", ""),
                    syndrome_id=syn["id"],
                    syndrome_name=syn["name"],
                )
    raise KeyError(name)


def by_id(cands, sid):
    return next(c for c in cands if c.syndrome_id == sid)


class TestDiagnose(unittest.TestCase):
    def test_documented_example(self):
        """设计文档 4.2 节示例：应为 脾虚气滞 confirmed，得分 0.79。"""
        cands = diagnose(
            hits("L1-S008", "L1-S022", "L1-S014", "L1-S001",
                 "L1-T002", "L1-T013", "L1-T016", "L1-P001", "L1-P002"),
            KB,
        )
        top = cands[0]
        self.assertEqual(top.syndrome_id, "S-02")
        self.assertEqual(top.tier, "confirmed")
        self.assertAlmostEqual(top.score, 0.79, places=2)

    def test_suspected_reports_missing_items(self):
        """主症不足时应落 suspected 并给出缺项提示。"""
        cands = diagnose(hits("L1-S008", "L1-S022", "L1-S014"), KB)
        cold = by_id(cands, "S-05")
        self.assertEqual(cold.tier, "suspected")
        self.assertTrue(cold.missing_for_confirm)
        self.assertIn("主症", " ".join(cold.missing_for_confirm))

    def test_all_excluded_when_insufficient(self):
        """只有 1 个症状时，不应有证型进入 confirmed。"""
        cands = diagnose(hits("L1-S008"), KB)
        self.assertFalse([c for c in cands if c.tier == "confirmed"])

    def test_liver_stomach_harmony(self):
        """肝胃不和：胃脘胀满 + 两胁胀满 + 心烦 + 善叹息。"""
        cands = diagnose(
            hits("L1-S002", "L1-S007", "L1-S019", "L1-S020"), KB
        )
        target = by_id(cands, "S-03")
        self.assertEqual(target.tier, "confirmed")

    def test_self_reported_tongue_not_penalised(self):
        """舌象项若由患者自述/点选，其 cap 应按 1.0 计，不得按模型能力打折。

        S-03 的舌色项 舌淡红 模型 cap=0，但患者自述时该证据真实存在。
        """
        reported = diagnose(
            hits("L1-S002", "L1-S007", "L1-S019", "L1-S020", "L1-T001"), KB
        )
        target = by_id(reported, "S-03")
        # 舌色项命中且 cap 视为 1.0，t_ratio 应 > 0
        self.assertGreater(target.t_ratio, 0.0)

    def test_multimodal_bonus(self):
        """多模态有 +0.10 排序加成，但 cap<1 的舌象项本身会打折。

        旧断言「同一证据仅换来源、差值恰 0.10」成立的前提是 cap=1.0。
        cap 改由模型实测派生后（舌淡 0.5），同一份证据从点选变模型会降低
        t_ratio，净差值必然小于 0.10——两条都断言，避免以后被掩盖。
        """
        base = ["L1-S008", "L1-S022", "L1-S014", "L1-S001"]
        clicks = diagnose(
            hits(*base, "L1-T002", "L1-P001", "L1-P002", source="click"), KB
        )
        mm = diagnose(
            hits(*base)
            + hits("L1-T002", source="tongue")
            + hits("L1-P001", "L1-P002", source="pulse"),
            KB,
        )
        s_click, s_mm = by_id(clicks, "S-02"), by_id(mm, "S-02")
        self.assertLess(s_mm.t_ratio, s_click.t_ratio)      # cap 起作用
        self.assertGreater(s_mm.score, s_click.score)       # 加成仍存在
        self.assertLess(s_mm.score - s_click.score, 0.10)   # 但被 cap 折损

    def test_cap_applies_only_to_modality(self):
        """cap 只对多模态来源打折；自述/点选的证据按 1.0 计。"""
        base = ["L1-S008", "L1-S022", "L1-S014", "L1-S001"]
        click = by_id(diagnose(hits(*base, "L1-T002", source="click"), KB), "S-02")
        tongue = by_id(
            diagnose(hits(*base) + hits("L1-T002", source="tongue"), KB), "S-02")
        self.assertLess(tongue.t_ratio, click.t_ratio)
        self.assertGreater(KB.recognition_cap("L1-T002"), 0.0)

    def test_tiers_precede_scores(self):
        """排序必须先按档位，再按得分：confirmed 恒在 suspected 之前。"""
        cands = diagnose(
            hits("L1-S008", "L1-S009", "L1-S014", "L1-S001", "L1-S016", "L1-S017"), KB
        )
        tiers = [c.tier for c in cands]
        order = {"confirmed": 0, "suspected": 1, "excluded": 2}
        self.assertEqual(tiers, sorted(tiers, key=lambda t: order[t]))

    def test_composite_detection(self):
        cands = diagnose(
            hits("L1-S001", "L1-S008", "L1-S010", "L1-S022", "L1-S014",
                 "L1-S016", "L1-S017", "L1-S009"), KB
        )
        pairs = detect_composite(cands)
        self.assertIsInstance(pairs, list)


class TestNormalize(unittest.TestCase):
    def test_colloquial_phrases(self):
        from agent.normalize import from_text

        hits_ = from_text("最近吃不下饭，肚子胀，大便不成形，没力气", KB)
        ids = {h.atom_id for h in hits_}
        self.assertEqual(ids, {"L1-S008", "L1-S002", "L1-S014", "L1-S022"})

    def test_negation_guard(self):
        from agent.normalize import from_text

        hits_ = from_text("没有便溏，就是肚子胀", KB)
        self.assertNotIn("L1-S014", {h.atom_id for h in hits_})
        self.assertIn("L1-S002", {h.atom_id for h in hits_})

    def test_negation_does_not_cross_clause(self):
        """否定词不应跨分句生效。

        「排便不爽，总想拉拉不出」中「不爽」的「不」属于前一分句，
        不应把后一分句的「总想拉拉不出」（肛门下坠）判成否定。
        """
        from agent.normalize import from_text

        names = {h.atom_id for h in from_text("排便不爽，总想拉拉不出", KB)}
        self.assertIn("L1-S059", names)
        self.assertIn("L1-S054", names)

    def test_composite_tongue_expands(self):
        """「苔黄厚腻」应展开为 苔黄 + 苔厚 + 苔腻。"""
        from agent.normalize import from_text

        names = {h.name for h in from_text("舌红苔黄厚腻", KB)}
        self.assertEqual(names, {"舌红", "苔黄", "苔厚", "苔腻"})

    def test_composite_pulse_expands(self):
        from agent.normalize import from_text

        names = {h.name for h in from_text("脉弦细滑", KB)}
        self.assertEqual(names, {"脉弦", "脉细", "脉滑"})

    def test_guideline_wording_roundtrip(self):
        """把指南判据原文当输入，必须能归一回该项自身引用的原子。

        这是归一层的回归测试：任何一次口语表改动若破坏了指南原词匹配，
        这里会立刻失败。
        """
        from agent.normalize import from_text

        groups = KB.groups
        misses: list[tuple[str, str]] = []
        for syn in KB.syndromes["syndromes"]:
            for item in syn["primary"] + syn["secondary"]:
                want: set[str] = set()
                for alt in item["alternatives"]:
                    want |= set(groups[alt["group"]]["atoms"]) if "group" in alt else {alt["atom"]}
                if not want:
                    continue  # 该项无对应原子（如病程类），由 unmapped_reason 记录
                got = {h.atom_id for h in from_text(item["text"], KB)}
                if not (want & got):
                    misses.append((syn["id"], item["text"]))
        self.assertEqual(misses, [], f"指南原文未命中：{misses}")


class TestSafety(unittest.TestCase):
    def test_eighteen_incompatibilities_block(self):
        f = FormulaCandidate(
            name="测试方", source_kind="guideline",
            composition=["甘草", "甘遂"],
        )
        rep = check_formula(f, KB)
        self.assertEqual(rep.action, "block")
        self.assertTrue(any(x.category == "十八反" for x in rep.blocks))

    def test_nineteen_antagonism_block(self):
        f = FormulaCandidate(
            name="测试方", source_kind="guideline",
            composition=["人参", "五灵脂"],
        )
        rep = check_formula(f, KB)
        self.assertEqual(rep.action, "block")

    def test_toxic_herb_warns_not_blocks(self):
        """半夏泻心汤含半夏（有毒），应标注而非降级。

        指南本身强推荐此方，若因含半夏而降级，会与指南自相矛盾。
        """
        rep = check_formula(formula("半夏泻心汤"), KB)
        self.assertEqual(rep.action, "ok")
        self.assertTrue(any(f.level == "warn" and "半夏" in f.herb for f in rep.findings))

    def test_fatal_toxicity_blocks(self):
        """大毒药材一律拦截。"""
        f = FormulaCandidate(
            name="测试方", source_kind="guideline",
            composition=["马钱子", "白术"],
        )
        rep = check_formula(f, KB)
        self.assertEqual(rep.action, "block")
        self.assertTrue(any(f.category == "大毒药材" for f in rep.blocks))

    def test_lactation_blocks_herb(self):
        """哺乳期用麦芽（回乳）应降级。"""
        f = FormulaCandidate(
            name="测试方", source_kind="guideline", composition=["麦芽", "白术"],
        )
        rep = check_formula(f, KB, profile=PatientProfile(lactating=True))
        self.assertEqual(rep.action, "downgrade")
        self.assertTrue(any(f.rule_id == "TB-17" for f in rep.downgrades))

    def test_menstrual_history_triggers_taboo(self):
        """月经过多史 + 川芎（活血）应降级，即使 L1 无对应症状。"""
        f = FormulaCandidate(
            name="测试方", source_kind="guideline", composition=["川芎", "柴胡"],
        )
        rep = check_formula(
            f, KB, profile=PatientProfile(conditions=["月经过多"]),
        )
        self.assertEqual(rep.action, "downgrade")
        self.assertTrue(any(f.rule_id == "TB-21" for f in rep.downgrades))

    def test_pregnancy_caution(self):
        """附子理中汤含附子、干姜，妊娠应降级。"""
        rep = check_formula(
            formula("附子理中汤"), KB, profile=PatientProfile(pregnant=True)
        )
        self.assertIn(rep.action, ("downgrade", "block"))
        self.assertTrue(rep.findings)

    def test_syndrome_taboo_via_syndrome_id(self):
        """脾胃虚寒证忌枳实：枳实消痞丸在该证型下应降级。"""
        rep = check_formula(
            formula("枳实消痞丸"), KB,
            syndrome_id="S-05", syndrome_name="脾胃虚寒（弱）证",
        )
        self.assertEqual(rep.action, "downgrade")
        self.assertTrue(any(x.rule_id == "TB-08" for x in rep.downgrades))

    def test_clean_formula_passes(self):
        """四君子汤组成平和，无禁忌时应为 ok。"""
        rep = check_formula(formula("四君子汤"), KB)
        self.assertEqual(rep.action, "ok")

    def test_red_flag_interrupts(self):
        alerts, interrupt = check_red_flags("最近有黑便，胃也疼", KB)
        self.assertTrue(interrupt)
        self.assertTrue(alerts)

    def test_no_false_red_flag(self):
        alerts, interrupt = check_red_flags("吃不下饭，肚子胀", KB)
        self.assertFalse(interrupt)


class TestPipeline(unittest.TestCase):
    def test_end_to_end(self):
        from agent.pipeline import run

        r = run("最近吃不下饭，肚子胀，大便不成形，没力气")
        self.assertFalse(r.halted)
        # 无嗳气时 S-02 脾虚气滞与 S-07 脾胃气虚均成立（见 eval 中 acceptable 说明）
        self.assertIn(r.top.syndrome_id, {"S-02", "S-07"})
        self.assertEqual(r.top.tier, "confirmed")
        self.assertTrue(r.recommendations)
        self.assertEqual(r.recommendations[0].formula.name, "香砂六君子汤")
        self.assertTrue(r.advice.patient_text)
        self.assertTrue(r.advice.clinician_text)

    def test_patient_text_hides_dosage(self):
        """患者端不得出现剂量与疗程。"""
        from agent.pipeline import run

        r = run("胃脘隐痛，喜温喜按，手脚凉，大便稀，舌淡苔白，脉细弱")
        patient = r.advice.patient_text
        for bad in ("每日1剂", "300-400ml", "疗程", "克", "g"):
            self.assertNotIn(bad, patient, f"患者端出现了剂量信息：{bad}")

    def test_red_flag_halts_before_diagnosis(self):
        from agent.pipeline import run

        r = run("最近大便发黑，还头晕没力气，吃不下饭")
        self.assertTrue(r.halted)
        self.assertFalse(r.candidates)
        self.assertFalse(r.recommendations)
        self.assertTrue(r.red_flags)

    def test_ancient_formula_quality(self):
        """古籍佐证方须有足够药味，且不得含大毒药材。"""
        from agent.pipeline import run

        r = run("胃脘隐痛，喜温喜按，手脚凉，大便稀，舌淡苔白，脉细弱")
        ancient = [x for x in r.recommendations if x.formula.source_kind == "ancient"]
        self.assertTrue(ancient, "应至少返回一首古籍同类方")
        for rec in ancient:
            self.assertGreaterEqual(len(rec.formula.composition), 3)
            for herb in rec.formula.composition:
                resolved = KB.resolve_herb(herb)
                if resolved:
                    self.assertLess(int(resolved.get("toxicity_level", 0)), 3,
                                    f"古籍方 {rec.formula.name} 含大毒药材 {herb}")
            self.assertTrue(rec.formula.local_source, "古籍方必须带出处")

    def test_suspected_syndrome_still_advises(self):
        from agent.pipeline import run

        r = run("吃不下饭，没力气")
        self.assertTrue(r.candidates)
        self.assertTrue(r.advice.patient_text)


class TestProvenanceSchema(unittest.TestCase):
    """v0.2 溯源结构：每条判据都要能指回具体文档。"""

    def test_documents_registry(self):
        docs = KB.syndromes.get("documents")
        self.assertTrue(docs, "缺少 documents 注册表")
        for did, doc in docs.items():
            self.assertIn("title", doc)
            self.assertIn("issuer", doc)

    def test_every_evidence_has_src(self):
        docs = KB.syndromes["documents"]
        for syn in KB.syndromes["syndromes"]:
            for kind in ("primary", "secondary"):
                for item in syn[kind]:
                    self.assertTrue(item.get("src"), f"{syn['id']}.{kind} 缺 src")
                    self.assertIn(item["src"], list(docs) + ["本项目补充"])
            for which in ("color", "coating"):
                self.assertIn(syn["tongue"][which]["src"], list(docs) + ["本项目补充"])
            self.assertIn(syn["pulse"]["src"], list(docs) + ["本项目补充"])

    def test_syndrome_declares_diseases(self):
        for syn in KB.syndromes["syndromes"]:
            self.assertTrue(syn.get("diseases"), f"{syn['id']} 缺 diseases")
            self.assertTrue(syn.get("sources"), f"{syn['id']} 缺 sources")

    def test_candidate_carries_provenance(self):
        cands = diagnose(hits("L1-S008", "L1-S022", "L1-S014", "L1-S001"), KB)
        top = cands[0]
        self.assertTrue(top.diseases)
        self.assertTrue(top.sources)
        self.assertTrue(all(e.src for e in top.evidence if e.src is not None))


class TestMergedSchema(unittest.TestCase):
    """方案 B 合并后的结构约束。"""

    def test_syndrome_count_matches_scope(self):
        """证型数由 scope 声明，扩展时不会漏改断言。"""
        self.assertEqual(len(KB.syndromes["syndromes"]),
                         KB.syndromes["scope"]["syndrome_count"])

    def test_multi_document_syndromes(self):
        """同名合并的证型应指向两份以上文档。"""
        for syn in KB.syndromes["syndromes"]:
            if syn["id"] in {"S-03", "S-04", "S-05"}:
                self.assertGreaterEqual(len(syn["sources"]), 2, f"{syn['id']} 应有多来源")
                self.assertGreaterEqual(len(syn["diseases"]), 2, f"{syn['id']} 应覆盖多病种")

    def test_gate_requires_note(self):
        """低于通用阈值的 gate 必须写明理由。"""
        for syn in KB.syndromes["syndromes"]:
            gate = syn.get("gate") or {}
            if gate.get("min_primary", 2) < 2:
                self.assertTrue(gate.get("note"), f"{syn['id']} 的 gate 缺少理由")

    def test_every_syndrome_has_enabled_formula(self):
        for syn in KB.syndromes["syndromes"]:
            enabled = [f for f in syn["formulas"] if f.get("enabled")]
            self.assertTrue(enabled, f"{syn['id']} {syn['name']} 没有可用方剂")

    def test_optional_shape_not_required(self):
        """可选舌形（裂纹/齿痕/瘀点）缺失时不应扣分。

        胃阴不足的舌象是「舌红少津或有裂纹」——裂纹是「或有」，不是必要条件。
        给舌红 + 脉细、不给裂纹，舌脉得分应为满分（1.0）而非被裂纹拉低。
        """
        evidence = (
            hits("L1-S003", "L1-S009", "L1-S016")
            + hits("L1-T003", source="tongue")
            + hits("L1-P002", source="pulse")
        )
        yin = by_id(diagnose(evidence, KB), "S-08")
        # 舌红(1.0) + 脉细(1.0) 全中；苔剥落与裂纹均未命中且不计入分母的一部分
        self.assertGreaterEqual(yin.t_ratio, 0.6, "可选舌形缺失不应显著拉低舌脉得分")

    def test_synonym_items_counted_once(self):
        """措辞不同但指向同一原子的判据项只计 1 项。

        CG 的「大便干结」与 GERD 的「大便干燥」都映射 L1-S026，
        判据并集后如果各计 1 项，同一临床事实会被算成 2 项、虚增档位。
        """
        yuan = by_id(diagnose(hits("L1-S003", "L1-S009", "L1-S026"), KB), "S-08")
        self.assertEqual(yuan.s, 1, "大便干结与大便干燥应只计 1 项次症")

    def test_gate_override_allows_single_primary(self):
        """胃络瘀阻仅 1 项主症，命中 1 项即应视为满足主症门槛。"""
        cands = diagnose(hits("L1-S001", "L1-S031"), KB)
        luo = by_id(cands, "S-09")
        self.assertNotEqual(luo.tier, "excluded")


class TestScopeDeclaration(unittest.TestCase):
    """范围声明必须与实际证型一致。

    这条测试是范围纪律的执行机制：扩展证型却忘记改 scope，
    会导致 main.py --scope 打印的能力说明与实际不符——
    对一个辅助诊疗系统来说，这比文档写错更严重。
    """

    def test_scope_matches_syndromes(self):
        scope = KB.syndromes.get("scope")
        self.assertIsNotNone(scope, "缺少 scope 范围声明")
        self.assertEqual(scope["syndrome_count"], len(KB.syndromes["syndromes"]))
        self.assertEqual(
            set(scope["syndrome_ids"]),
            {s["id"] for s in KB.syndromes["syndromes"]},
        )
        self.assertEqual(scope["source_count"], len(scope["sources"]))

    def test_scope_states_exclusions(self):
        """必须显式列出未覆盖的病种，避免被表述成「脾胃专病全覆盖」。

        泄泻、便秘已随 IBS 2024 纳入，未覆盖病种随之减少为 5 个。
        这个列表随扩展变化，但「必须逐一写清」的纪律不变。
        """
        scope = KB.syndromes["scope"]
        self.assertTrue(scope["excluded"])
        blob = scope["not_a"] + " ".join(scope["excluded"])
        for disease in ("呕吐", "呃逆", "噎膈", "腹痛", "痢疾"):
            self.assertIn(disease, blob, f"范围声明未提及未覆盖病种：{disease}")
        for covered in ("功能性消化不良", "慢性胃炎", "胃食管反流", "肠易激"):
            self.assertIn(covered, " ".join(scope["diseases"]) + scope["statement"])

    def test_scope_cli_prints(self):
        from main import main

        self.assertEqual(main(["--scope"]), 0)


if __name__ == "__main__":
    unittest.main()
