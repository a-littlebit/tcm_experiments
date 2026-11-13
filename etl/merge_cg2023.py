"""把《慢性胃炎中医诊疗专家共识(2023)》并入主证型集（方案 B：证型不绑病种）。

方案 B 的合并规则
-----------------
1. 同一证型只保留一个条目，`diseases` 列出适用病种，`sources` 列出全部出处。
2. 判据取并集：两份文档的判据项去重后合并；同名项只保留一条，`src` 记首次出现处。
3. 判据门槛不变：主症≥2 且 次症≥2（三份文档用的是同一条规则）。
4. 证型 id 去掉 `FD-` 前缀——既然不绑病种，前缀就是错的。

合并映射
--------
| 原 | 新 | 说明 |
|---|---|---|
| FD-01~05 | S-01~05 | 保持顺序，仅换 id |
| CG-01 肝胃气滞 | 并入 S-03 肝胃不和 | 主症逐字相同，次症是子集 |
| CG-03 脾胃湿热 | 并入 S-04 脾胃湿热 | 同名，主症并集 2→4 项 |
| CG-05 脾胃虚寒 | 并入 S-05 脾胃虚寒 | 主症同义，次症并集 +1 项 |
| CG-02 肝胃郁热 | 新增 S-06 | |
| CG-04 脾胃气虚 | 新增 S-07 | 与 S-02 脾虚气滞不同：无「气滞」 |
| CG-06 胃阴不足 | 新增 S-08 | |
| CG-07 胃络瘀阻 | 新增 S-09 | |

运行
----
    uv run python etl/merge_cg2023.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "knowledge" / "syndromes.json"
PENDING = ROOT / "knowledge" / "pending" / "cg2023.json"

ID_MAP = {"FD-01": "S-01", "FD-02": "S-02", "FD-03": "S-03",
          "FD-04": "S-04", "FD-05": "S-05"}

# 并入关系：主证型 id -> 待合并证型 id
FOLD_INTO = {"S-03": "CG-01", "S-04": "CG-03", "S-05": "CG-05"}
NEW_IDS = {"CG-02": "S-06", "CG-04": "S-07", "CG-06": "S-08", "CG-07": "S-09"}


def main() -> None:
    main_doc = json.loads(MAIN.read_text(encoding="utf-8"))
    pend = json.loads(PENDING.read_text(encoding="utf-8"))
    if any(k.startswith("CG-") for k in main_doc["documents"]):
        print("已合并过，跳过")
        return

    main_doc["documents"].update(pend["documents"])
    main_doc["version"] = "0.3.0"
    main_doc["schema_note"] += " v0.3：证型不绑病种（方案 B），判据按文档并集合并。"

    by_old_id = {s["id"]: s for s in main_doc["syndromes"]}
    pend_by_id = {s["id"]: s for s in pend["syndromes"]}

    merged: list[dict] = []
    notes: dict[str, str] = {}

    for old_id, syn in by_old_id.items():
        syn["id"] = ID_MAP[old_id]
        # 原证型的 diseases 已指向 WFCMS-FD，保持；病种名改为中性表述
        for d in syn["diseases"]:
            if d["name"] == "功能性消化不良":
                d["name"] = "功能性消化不良（FD）"
        merged.append(syn)

    by_id = {s["id"]: s for s in merged}

    # ---- 并入：S-03 肝胃不和 ← CG-01 ----
    s3, cg01 = by_id["S-03"], pend_by_id["CG-01"]
    s3["diseases"].append({"name": "慢性胃炎", "doc": "CG-2023"})
    s3["sources"].append({"doc": "CG-2023", "syndrome_clause": "1.1.1", "treatment_clause": "2.1.1"})
    # CG-01 的主症、次症是 S-03 的子集（仅措辞差异），不新增判据项
    s3["fold_in_note"] = (
        "并入 CG-01 肝胃气滞证。其主症「胃脘胀满或胀痛、胁肋部胀满不适或疼痛」与本节逐字同义，"
        "次症「情志诱发加重、嗳气频作」为本节 4 项次症的子集，故判据不新增。"
    )
    notes["S-03"] = s3["fold_in_note"]

    # ---- 并入：S-04 脾胃湿热 ← CG-03 ----
    s4, cg03 = by_id["S-04"], pend_by_id["CG-03"]
    s4["diseases"].append({"name": "慢性胃炎", "doc": "CG-2023"})
    s4["sources"].append({"doc": "CG-2023", "syndrome_clause": "1.2", "treatment_clause": "2.2"})
    # 主症并集：痞满或疼痛（已含）+ 身体困重、大便黏滞
    s4["primary"].append(dict(cg03["primary"][1]))   # 身体困重
    s4["primary"][-1]["no"] = 3
    s4["primary"].append(dict(cg03["primary"][2]))   # 大便黏滞或溏滞
    s4["primary"][-1]["no"] = 4
    # 次症并集：保留 FD 4 项，加 CG 的口臭、精神困倦（口苦已在主症2，食少纳呆≈纳呆
    s4["secondary"].append(dict(cg03["secondary"][2]))  # 口臭
    s4["secondary"][-1]["no"] = 5
    s4["secondary"].append(dict(cg03["secondary"][3]))  # 精神困倦
    s4["secondary"][-1]["no"] = 6
    # 方剂：加入黄连温胆汤
    s4["formulas"].extend(dict(f) for f in cg03["formulas"])
    s4["fold_in_note"] = (
        "并入 CG-03 脾胃湿热证。主症由 2 项扩为 4 项（新增身体困重、大便黏滞或溏滞），"
        "次症由 4 项扩为 6 项（新增口臭、精神困倦）。CG 的「食少纳呆」并入现有「纳呆」，"
        "「口苦」已在本证主症②，故不重复计项。舌象保留更严的「苔黄厚腻」（CG 作「苔黄腻」）。"
    )
    notes["S-04"] = s4["fold_in_note"]

    # ---- 并入：S-05 脾胃虚寒 ← CG-05 ----
    s5, cg05 = by_id["S-05"], pend_by_id["CG-05"]
    s5["diseases"].append({"name": "慢性胃炎", "doc": "CG-2023"})
    s5["sources"].append({"doc": "CG-2023", "syndrome_clause": "1.3.2", "treatment_clause": "2.3.2"})
    # 主症：CG 的「胃痛隐隐，绵绵不休」与本节「胃脘隐痛」同义，加修饰说明不改判据结构
    s5["primary"][0]["src_note"] = "CG-2023 作「胃痛隐隐，绵绵不休」，更强调持续性"
    # 次症并集：加「劳累或受凉后发作或加重」
    s5["secondary"].append({
        "no": 6, "text": "劳累或受凉后发作或加重", "src": "CG-2023",
        "alternatives": [{"atom": "L1-S006"}],
    })
    s5["formulas"].extend(dict(f) for f in cg05["formulas"])
    s5["fold_in_note"] = (
        "并入 CG-05 脾胃虚寒证。次症新增「劳累或受凉后发作或加重」1 项；"
        "新增黄芪建中汤合理中汤，但该方剂量在原文被截断，enabled=false。"
    )
    notes["S-05"] = s5["fold_in_note"]

    # ---- 新增 S-06 ~ S-09 ----
    for cg_id, new_id in NEW_IDS.items():
        syn = dict(pend_by_id[cg_id])
        syn["id"] = new_id
        for d in syn.get("diseases") or []:
            if d["name"] == "慢性胃炎":
                d["name"] = "慢性胃炎"
        merged.append(syn)

    merged.sort(key=lambda s: s["id"])
    main_doc["syndromes"] = merged

    scope = main_doc["scope"]
    scope["statement"] = "功能性消化不良（FD）与慢性胃炎的证型判定与选方辅助工具"
    scope["not_a"] = (
        "不是「脾胃专病辅助诊疗系统」。泄泻、便秘、呕吐、呃逆、噎膈、腹痛、痢疾"
        "七个脾胃病种均未覆盖；不做疾病诊断（不区分 FD 与慢性胃炎，需胃镜）。"
    )
    scope["diseases"] = ["功能性消化不良（FD）", "慢性胃炎"]
    scope["syndrome_count"] = len(merged)
    scope["syndrome_ids"] = [s["id"] for s in merged]
    scope["syndrome_names"] = [s["name"] for s in merged]
    scope["sources"] = [d["title"] for d in main_doc["documents"].values()]
    scope["source_count"] = len(main_doc["documents"])
    scope["document_ids"] = list(main_doc["documents"])
    scope["covered"] = [
        f"{len(merged)} 个证型的判定与推荐方（FD 5 个 + 慢性胃炎 7 个，其中 3 个为同名合并）",
        "十八反/十九畏/妊娠/症状级禁忌的安全校验",
        "古籍同类方佐证（来自本地方剂库，非判据来源）",
    ]
    scope["excluded"] = [
        "疾病诊断：不区分 FD 与慢性胃炎、消化性溃疡等（需胃镜）",
        "其他脾胃病种：泄泻、便秘、呕吐、呃逆、噎膈、腹痛、痢疾",
        "其他证型：脾虚湿盛、肝郁脾虚、脾肾阳虚、肠道津亏、饮食伤胃、痰湿中阻等",
        "中成药推荐（数据中已备，输出层关闭）",
        "针刺、耳穴、穴位埋线等其他疗法",
        "长期随访与疗效追踪",
    ]

    MAIN.write_text(json.dumps(main_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"合并完成：{len(merged)} 证型，{len(main_doc['documents'])} 份文档")
    for s in merged:
        n_f = sum(1 for f in s["formulas"] if f.get("enabled"))
        print(f"  {s['id']} {s['name']:<14} 主症{len(s['primary'])} 次症{len(s['secondary'])} 方{n_f}")


if __name__ == "__main__":
    main()
