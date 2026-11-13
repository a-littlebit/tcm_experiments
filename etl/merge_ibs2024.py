"""把 IBS 2024 共识并入主证型集。

映射
----
| IBS 证型 | 处理 |
|---|---|
| IBS-M 寒热错杂证 | 并入 S-01（同名） |
| IBS-D 肝郁脾虚/脾虚湿盛/脾肾阳虚(泄泻)/大肠湿热 | 新增 S-15~S-18 |
| IBS-C 肝郁气滞/大肠燥热/阴虚肠燥/脾肾阳虚(便秘)/肺脾气虚 | 新增 S-19~S-23 |

同时把共识 1.1.4「报警征象」补入 red_flags（标 src=IBS-2024）。

运行
----
    uv run python etl/merge_ibs2024.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "knowledge" / "syndromes.json"
PENDING = ROOT / "knowledge" / "pending" / "ibs2024.json"

DOC_ID = "IBS-2024"
DISEASE = "肠易激综合征"

FOLD = {"IBS-10": ("S-01", "3.3", "4.2.3")}
NEW_IDS = ["S-15", "S-16", "S-17", "S-18", "S-19", "S-20", "S-21", "S-22", "S-23"]

# 共识 1.1.4 报警征象。红字为本项目新增（原有 6 条已覆盖 贫血/消瘦/年龄>40）
NEW_RED_FLAGS = [
    {"id": "RF-07", "text": "便血或粪便隐血试验阳性",
     "keywords": ["便血", "大便带血", "隐血阳性", "大便潜血"],
     "action": "立即中断辨证流程，提示急诊/消化科就医", "interrupt": True, "src": DOC_ID},
    {"id": "RF-08", "text": "夜间排便或夜间痛醒",
     "keywords": ["夜间排便", "夜里拉肚子", "睡着被疼醒", "夜间腹泻"],
     "action": "提示排查器质性疾病", "interrupt": True, "src": DOC_ID},
    {"id": "RF-09", "text": "腹部包块或腹水",
     "keywords": ["腹部包块", "肚子里有肿块", "腹水", "肚子胀大发硬"],
     "action": "立即中断辨证流程，提示急诊就医", "interrupt": True, "src": DOC_ID},
    {"id": "RF-10", "text": "发热伴消化道症状",
     "keywords": ["发热", "发烧", "体温升高"],
     "action": "提示排查感染或炎症性肠病", "interrupt": True, "src": DOC_ID},
    {"id": "RF-11", "text": "非刻意体重减轻（近半年明显下降）",
     "keywords": ["非刻意体重减轻", "没减肥却瘦了", "半年瘦了"],
     "action": "提示排查器质性疾病", "interrupt": True, "src": DOC_ID},
    {"id": "RF-12", "text": "结直肠癌或炎症性肠病家族史",
     "keywords": ["肠癌家族史", "结肠癌家族史", "克罗恩病", "溃疡性结肠炎"],
     "action": "建议结肠镜检查后再行辨证", "interrupt": False, "src": DOC_ID},
]


def _append_unique(target: list[dict], items: list[dict]) -> int:
    existing = {it["text"] for it in target}
    n = 0
    for it in items:
        if it["text"] in existing:
            continue
        new_item = dict(it)
        new_item["no"] = len(target) + 1
        target.append(new_item)
        existing.add(it["text"])
        n += 1
    return n


def main() -> None:
    main_doc = json.loads(MAIN.read_text(encoding="utf-8"))
    pend = json.loads(PENDING.read_text(encoding="utf-8"))
    if DOC_ID in main_doc["documents"]:
        print("已合并过，跳过")
        return

    main_doc["documents"].update(pend["documents"])
    main_doc["version"] = "0.5.0"
    by_id = {s["id"]: s for s in main_doc["syndromes"]}
    pend_by_id = {s["id"]: s for s in pend["syndromes"]}

    # ---- 同名并入 S-01 ----
    for gid, (tid, clause, tx) in FOLD.items():
        src = pend_by_id[gid]
        tgt = by_id[tid]
        tgt["diseases"].append({"name": DISEASE, "doc": DOC_ID})
        tgt["sources"].append({"doc": DOC_ID, "syndrome_clause": clause, "treatment_clause": tx})
        ap = _append_unique(tgt["primary"], src["primary"])
        as_ = _append_unique(tgt["secondary"], src["secondary"])
        tgt["formulas"].extend(dict(f) for f in src["formulas"])
        tgt.setdefault("fold_in_notes", []).append(
            f"并入 IBS-2024 §3.3 寒热错杂证（IBS-M，病位在肠）。"
            f"新增主症 {ap} 项、次症 {as_} 项、方剂 {len(src['formulas'])} 首。"
            "注意：本证与 FD 的中焦寒热错杂表现不同，判据取并集后主症较多，"
            "临床需结合病位（胃脘 vs 肠）判断。"
        )
        print(f"  {tid} ← {gid}：主症+{ap} 次症+{as_}")

    # ---- 新增 9 个 ----
    new_specs = [s for s in pend["syndromes"] if s["id"] not in FOLD]
    assert len(new_specs) == len(NEW_IDS)
    for nid, spec in zip(NEW_IDS, new_specs):
        syn = dict(spec)
        syn["id"] = nid
        syn.pop("fold_into", None)
        # 条款号按 3.1.1 / 3.1.2 / ... 顺序推算
        idx = int(spec["id"].split("-")[1])
        if idx <= 4:
            clause, tx = f"3.1.{idx}", f"4.2.1.{idx}"
        else:
            k = idx - 4
            clause, tx = f"3.2.{k}", f"4.2.2.{k}"
        syn["sources"] = [{"doc": DOC_ID, "syndrome_clause": clause, "treatment_clause": tx}]
        main_doc["syndromes"].append(syn)
        print(f"  {nid} + {syn['name']}（{spec['subtype']}）")

    # ---- 报警征象 ----
    existing_rf = {r["id"] for r in main_doc["red_flags"]}
    added = 0
    for rf in NEW_RED_FLAGS:
        if rf["id"] not in existing_rf:
            main_doc["red_flags"].append(rf)
            added += 1
    print(f"  红旗症状 +{added} 条（IBS-2024 §1.1.4）")

    main_doc["syndromes"].sort(key=lambda s: s["id"])

    # ---- scope ----
    scope = main_doc["scope"]
    n = len(main_doc["syndromes"])
    scope["statement"] = "脾胃系常见病（FD、慢性胃炎、胃食管反流病、肠易激综合征）的证型判定与选方辅助工具"
    scope["not_a"] = (
        "不是「脾胃专病全覆盖系统」。呕吐、呃逆、噎膈、腹痛（独立病种）、痢疾仍无分级判据文档，"
        "未纳入；不做疾病诊断（病种鉴别需胃镜、肠镜、食管 pH 监测等）。"
    )
    scope["diseases"] = ["功能性消化不良（FD）", "慢性胃炎", "胃食管反流病", DISEASE]
    scope["syndrome_count"] = n
    scope["syndrome_ids"] = [s["id"] for s in main_doc["syndromes"]]
    scope["syndrome_names"] = [s["name"] for s in main_doc["syndromes"]]
    scope["sources"] = [d["title"] for d in main_doc["documents"].values()]
    scope["source_count"] = len(main_doc["documents"])
    scope["document_ids"] = list(main_doc["documents"])
    scope["covered"] = [
        f"{n} 个证型的判定与推荐方（{scope['source_count']} 份文档，同名证型已合并）",
        "病种：功能性消化不良、慢性胃炎、胃食管反流病、肠易激综合征（含泄泻型与便秘型）",
        "十八反/十九畏/妊娠/症状级禁忌的安全校验",
        "古籍同类方佐证（来自本地方剂库，非判据来源）",
    ]
    scope["excluded"] = [
        "疾病诊断：不区分各病种（需胃镜/肠镜/食管 pH 监测）",
        "未覆盖病种：呕吐、呃逆、噎膈、腹痛（独立病种）、痢疾",
        "中成药推荐（数据中已备，输出层关闭）",
        "针刺、耳穴、穴位埋线等其他疗法",
        "长期随访与疗效追踪",
    ]

    MAIN.write_text(json.dumps(main_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"合并完成：{n} 证型，{len(main_doc['documents'])} 份文档，{len(main_doc['red_flags'])} 条红旗")


if __name__ == "__main__":
    main()
