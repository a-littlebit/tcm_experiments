"""把《消化性溃疡中医诊疗专家共识意见(2017)》登记为第 6 份文档。

重要：本文档的证候诊断规则是「主症必备，加次症 2 项以上」，
与其他 4 份共识的「主症 2 项 + 次症 2 项」不同。
因此**不合并判据**，只做三件事：
1. 登记文档
2. 给 6 个同名证型追加 diseases / sources
3. 追加本文档独有且组成完整的方剂（按名称去重）

6 个证型全部同名并入，不新增证型：
肝胃不和→S-03、脾胃虚弱(寒)→S-05、脾胃湿热→S-04、
肝胃郁热→S-06、胃阴不足→S-08、胃络瘀阻→S-09。

运行
----
    uv run python etl/merge_pu2017.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "knowledge" / "syndromes.json"

DOC_ID = "PU-2017"
DISEASE = "消化性溃疡"

MAP = {
    "S-03": ("3.1", "4.3.1", "肝胃不和证", [
        {"name": "柴胡疏肝散", "composition": ["柴胡", "香附", "川芎", "陈皮", "枳壳", "白芍", "炙甘草"],
         "dose": "原共识未给单味剂量，按《景岳全书》常规用量，需医师裁定", "enabled": False}]),
    "S-05": ("3.2", "4.3.2", "脾胃虚弱(寒)证", [
        {"name": "黄芪建中汤", "composition": ["黄芪", "白芍", "桂枝", "炙甘草", "生姜", "饴糖", "大枣"],
         "dose": "原共识未给单味剂量，需医师裁定", "enabled": False}]),
    "S-04": ("3.3", "4.3.3", "脾胃湿热证", [
        {"name": "连朴饮", "composition": ["黄连", "厚朴", "石菖蒲", "半夏", "淡豆豉", "栀子", "芦根"],
         "dose": "原共识未给单味剂量，需医师裁定", "enabled": False}]),
    "S-06": ("3.4", "4.3.4", "肝胃郁热证", [
        {"name": "化肝煎合左金丸",
         "composition": ["陈皮", "青皮", "牡丹皮", "栀子", "白芍", "浙贝母", "泽泻", "黄连", "吴茱萸"],
         "dose": "原共识未给单味剂量，需医师裁定", "enabled": False}]),
    "S-08": ("3.5", "4.3.5", "胃阴不足证", [
        {"name": "益胃汤", "composition": ["沙参", "麦冬", "冰糖", "生地黄", "玉竹"],
         "dose": "原共识未给单味剂量，需医师裁定", "enabled": False}]),
    "S-09": ("3.6", "4.3.6", "胃络瘀阻证", [
        {"name": "失笑散合丹参饮", "composition": ["生蒲黄", "五灵脂", "丹参", "檀香", "砂仁"],
         "dose": "原共识未给单味剂量，需医师裁定", "enabled": False}]),
}

PATENT = ["气滞胃痛颗粒", "三九胃泰颗粒", "胃热清胶囊", "复方田七胃痛胶囊",
          "金胃泰胶囊", "甘海胃康胶囊", "胃康胶囊", "东方胃药胶囊",
          "胃乃安胶囊", "香砂六君丸", "元胡止痛片", "健胃愈疡片", "安胃疡胶囊"]


def main() -> None:
    d = json.loads(MAIN.read_text(encoding="utf-8"))
    if DOC_ID in d["documents"]:
        print("已合并过，跳过")
        return

    d["documents"][DOC_ID] = {
        "title": "消化性溃疡中医诊疗专家共识意见(2017)",
        "issuer": "中华中医药学会脾胃病分会",
        "source": "中华中医药杂志, 2017, 32(9)",
        "clauses": {"syndrome_diagnosis": "三、辨证分型 1-6", "treatment": "四、3 辨证论治 3.1-3.6"},
        "diagnostic_rule": "主症必备，加次症 2 项以上即可诊断（与其他文档规则不同）",
    }
    d["version"] = "0.6.0"
    by_id = {s["id"]: s for s in d["syndromes"]}

    added_formulas = 0
    for sid, (clause, tx, pu_name, formulas) in MAP.items():
        tgt = by_id[sid]
        tgt["diseases"].append({"name": DISEASE, "doc": DOC_ID})
        tgt["sources"].append({"doc": DOC_ID, "syndrome_clause": clause, "treatment_clause": tx})
        existing = {f["name"] for f in tgt["formulas"]}
        for f in formulas:
            if f["name"] in existing:
                continue
            tgt["formulas"].append({
                "name": f["name"], "type": "汤剂", "src": DOC_ID,
                "composition": f["composition"], "composition_dose": f["dose"],
                "modifications": [], "enabled": f["enabled"],
                "data_status": "incomplete" if not f["enabled"] else "complete",
                "data_note": "PU-2017 未给单味剂量，按项目原则不启用；该证型已有其他文档提供的完整方剂。",
            })
            added_formulas += 1
        tgt.setdefault("fold_in_notes", []).append(
            f"登记 PU-2017「{pu_name}」为适用病种之一。该共识判据规则为「主症必备+次症≥2」，"
            "与本项目通用的「主症≥2+次症≥2」不同，故未合并其判据项，仅登记出处与方药。"
        )
        print(f"  {sid} ← PU {pu_name}：+1 病种，+{len(formulas)} 方候选")

    # 中成药（输出层关闭，仅留档）
    d.setdefault("patent_medicines_catalog", {})[DOC_ID] = PATENT

    scope = d["scope"]
    scope["statement"] = (
        "脾胃系常见病（FD、慢性胃炎、胃食管反流病、肠易激综合征、消化性溃疡）"
        "的证型判定与选方辅助工具"
    )
    scope["diseases"] = ["功能性消化不良（FD）", "慢性胃炎", "胃食管反流病",
                         "肠易激综合征", DISEASE]
    scope["sources"] = [doc["title"] for doc in d["documents"].values()]
    scope["source_count"] = len(d["documents"])
    scope["document_ids"] = list(d["documents"])
    scope["covered"][0] = (
        f"{len(d['syndromes'])} 个证型的判定与推荐方（{scope['source_count']} 份文档，同名证型已合并）"
    )
    scope["covered"][1] = (
        "病种：功能性消化不良、慢性胃炎、胃食管反流病、肠易激综合征（含泄泻型与便秘型）、消化性溃疡"
    )
    scope["expansion_policy"] = (
        "每次新增证型或病种，必须同步更新本字段、syndrome_count 与实际条目保持一致；"
        "若新文档的诊断规则与通用规则不同，只能在 documents 中登记其规则，不得合并判据项。"
    )

    MAIN.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"完成：{len(d['syndromes'])} 证型 / {len(d['documents'])} 文档 / {len(scope['diseases'])} 病种")
    print(f"  新增方剂条目 {added_formulas} 首（均 enabled=false，剂量不全）")


if __name__ == "__main__":
    main()
