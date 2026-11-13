"""schema v0.1 -> v0.2 迁移：病种下沉 + 判据级溯源。

变更动机
--------
v0.1 假设"一个系统一个病种一份文档"，所以 `disease` 和 `source` 都在文件顶层。
扩展到慢性胃炎后会失效：同名证型（如脾胃湿热）在两个病种下判据不同，
必须能表达"这个证型属于哪些病种""这一条判据出自哪份文档"。

v0.2 结构
---------
- 顶层 `documents`：文档注册表，id -> {title, issuer, clauses}
- 每个证型 `diseases: [{name, doc}]`：该证型适用的病种
- 每个证型 `sources: [{doc, syndrome_clause, treatment_clause}]`
- 每个判据项 `src`：该条判据出自哪份文档（为将来合并多文档判据预留）
- 方剂、生活指导同样带 `src`

幂等：已是 v0.2 则跳过。

运行
----
    uv run python etl/migrate_schema_v2.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "knowledge" / "syndromes.json"

DOC_ID = "WFCMS-FD"


def main() -> None:
    d = json.loads(PATH.read_text(encoding="utf-8"))
    if d.get("version", "").startswith("0.2"):
        print("已是 v0.2，跳过")
        return

    old_src = d.pop("source")
    d.pop("disease", None)
    d.pop("disease_aliases", None)

    d["version"] = "0.2.0"
    d["schema_note"] = (
        "v0.2：documents 为文档注册表；证型带 diseases（适用病种）与 sources（出处）；"
        "每条判据、每首方、每条生活指导带 src 指向文档 id。"
        "为将来把多份指南的判据合并进同一证型预留。"
    )

    d["documents"] = {
        DOC_ID: {
            "title": old_src["doc"],
            "issuer": old_src["issuer"],
            "clauses": old_src["clauses"],
            "access": old_src.get("access", ""),
        }
    }

    disease_name = "功能性消化不良"
    for syn in d["syndromes"]:
        old_clauses = syn.pop("clauses")
        syn["diseases"] = [{"name": disease_name, "doc": DOC_ID}]
        syn["sources"] = [{
            "doc": DOC_ID,
            "syndrome_clause": old_clauses["syndrome"],
            "treatment_clause": old_clauses["treatment"],
        }]

        for kind in ("primary", "secondary"):
            for item in syn[kind]:
                item["src"] = DOC_ID
        for which in ("color", "coating"):
            syn["tongue"][which]["src"] = DOC_ID
        syn["pulse"]["src"] = DOC_ID
        for f in syn["formulas"]:
            f["src"] = DOC_ID

    for item in d.get("lifestyle", []):
        item["src"] = DOC_ID

    # 红旗症状是本项目补充的，不是指南原文 —— 出处必须如实标注
    for item in d.get("red_flags", []):
        item["src"] = "本项目补充"

    scope = d.get("scope") or {}
    scope["sources"] = [old_src["doc"]]
    scope["source_count"] = 1
    scope["document_ids"] = [DOC_ID]

    PATH.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已迁移到 v0.2：{len(d['syndromes'])} 证型，{len(d['documents'])} 份文档")


if __name__ == "__main__":
    main()
