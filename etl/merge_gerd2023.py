"""把 GERD 2023 共识并入主证型集（方案 B 的延续）。

映射
----
| GERD 证型 | 处理 |
|---|---|
| 肝胃郁热证 | 并入 S-06（同名） |
| 胃阴不足证 | 并入 S-08（同名） |
| 胆火上逆证 | 新增 S-10 |
| 气郁痰阻证 | 新增 S-11 |
| 胸阳不振证 | 新增 S-12 |
| 中虚气逆证 | 新增 S-13 |
| 脾虚湿热证 | 新增 S-14 |

并入时按判据项文本去重：同名项保留原条目（src 指向首次出现处），
新增项追加并标注 src=GERD-2023。判据门槛不变（主症2+次症2）。

运行
----
    uv run python etl/merge_gerd2023.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "knowledge" / "syndromes.json"
PENDING = ROOT / "knowledge" / "pending" / "gerd2023.json"

DOC_ID = "GERD-2023"
DISEASE = "胃食管反流病"

# 同名并入 + 各自的证型条款号（GERD-2023 的 3.x）
FOLD_INTO = {
    "GERD-01": ("S-06", "3.1", "4.2.1"),
    "GERD-07": ("S-08", "3.7", "4.2.7"),
}
NEW_IDS = {"GERD-02": "S-10", "GERD-03": "S-11", "GERD-04": "S-12",
           "GERD-05": "S-13", "GERD-06": "S-14"}


def _append_unique(target: list[dict], items: list[dict]) -> list[str]:
    """按 text 去重追加，返回真正新增的文本。"""
    existing = {it["text"] for it in target}
    added: list[str] = []
    for it in items:
        if it["text"] in existing:
            continue
        new_item = dict(it)
        new_item["no"] = len(target) + 1
        target.append(new_item)
        existing.add(it["text"])
        added.append(it["text"])
    return added


def main() -> None:
    main_doc = json.loads(MAIN.read_text(encoding="utf-8"))
    pend = json.loads(PENDING.read_text(encoding="utf-8"))
    if DOC_ID in main_doc["documents"]:
        print("已合并过，跳过")
        return

    main_doc["documents"].update(pend["documents"])
    main_doc["version"] = "0.4.0"
    by_id = {s["id"]: s for s in main_doc["syndromes"]}
    pend_by_id = {s["id"]: s for s in pend["syndromes"]}
    log: list[str] = []

    # ---- 同名并入 ----
    for gid, (tid, clause, tx_clause) in FOLD_INTO.items():
        src = pend_by_id[gid]
        tgt = by_id[tid]
        tgt["diseases"].append({"name": DISEASE, "doc": DOC_ID})
        tgt["sources"].append({
            "doc": DOC_ID, "syndrome_clause": clause, "treatment_clause": tx_clause,
        })
        added_p = _append_unique(tgt["primary"], src["primary"])
        added_s = _append_unique(tgt["secondary"], src["secondary"])
        tgt["formulas"].extend(dict(f) for f in src["formulas"])
        note = (
            f"并入 GERD-2023 {src['name']}（{src['overlaps_with']}）。"
            f"新增主症 {len(added_p)} 项、次症 {len(added_s)} 项、方剂 {len(src['formulas'])} 首。"
        )
        tgt.setdefault("fold_in_notes", []).append(note)
        log.append(f"{tid} ← {gid} {src['name']}：主症+{len(added_p)} 次症+{len(added_s)}")

    # ---- 新增 ----
    for gid, nid in NEW_IDS.items():
        syn = dict(pend_by_id[gid])
        syn["id"] = nid
        syn["diseases"] = [{"name": DISEASE, "doc": DOC_ID}]
        idx = list(NEW_IDS).index(gid)
        syn["sources"] = [{"doc": DOC_ID,
                           "syndrome_clause": f"3.{idx + 2}",
                           "treatment_clause": f"4.2.{idx + 2}"}]
        syn.pop("fold_into", None)
        main_doc["syndromes"].append(syn)
        log.append(f"{nid} + {syn['name']}")

    main_doc["syndromes"].sort(key=lambda s: s["id"])

    scope = main_doc["scope"]
    n = len(main_doc["syndromes"])
    scope["statement"] = "脾胃系常见病（FD、慢性胃炎、胃食管反流病）的证型判定与选方辅助工具"
    scope["not_a"] = (
        "不是「脾胃专病全覆盖系统」。泄泻、便秘、呕吐、呃逆、噎膈、腹痛、痢疾"
        "七个病种仍未覆盖；不做疾病诊断（不区分 FD、慢性胃炎与 GERD，需胃镜等检查）。"
    )
    scope["diseases"] = ["功能性消化不良（FD）", "慢性胃炎", DISEASE]
    scope["syndrome_count"] = n
    scope["syndrome_ids"] = [s["id"] for s in main_doc["syndromes"]]
    scope["syndrome_names"] = [s["name"] for s in main_doc["syndromes"]]
    scope["sources"] = [d["title"] for d in main_doc["documents"].values()]
    scope["source_count"] = len(main_doc["documents"])
    scope["document_ids"] = list(main_doc["documents"])
    scope["covered"] = [
        f"{n} 个证型的判定与推荐方（4 份文档，同名证型已合并）",
        "病种：功能性消化不良、慢性胃炎、胃食管反流病",
        "十八反/十九畏/妊娠/症状级禁忌的安全校验",
        "古籍同类方佐证（来自本地方剂库，非判据来源）",
    ]
    scope["excluded"] = [
        "疾病诊断：不区分 FD、慢性胃炎、GERD（需胃镜/食管 pH 监测）",
        "未覆盖病种：泄泻、便秘、呕吐、呃逆、噎膈、腹痛、痢疾",
        "其他证型：脾虚湿盛、肝郁脾虚、脾肾阳虚、肠道津亏、饮食伤胃、痰湿中阻等",
        "中成药推荐（数据中已备，输出层关闭）",
        "针刺、耳穴、穴位埋线等其他疗法",
        "长期随访与疗效追踪",
    ]

    MAIN.write_text(json.dumps(main_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"合并完成：{n} 证型，{len(main_doc['documents'])} 份文档")
    for line in log:
        print("  " + line)
    for s in main_doc["syndromes"]:
        n_f = sum(1 for f in s["formulas"] if f.get("enabled"))
        print(f"  {s['id']} {s['name']:<14} 主症{len(s['primary'])} 次症{len(s['secondary'])} 方{n_f}")


if __name__ == "__main__":
    main()
