"""构建药材属性表 knowledge/herb_properties.json。

数据源：SymMap v2.0 SMHB（698 味，源自《中国药典》2015/2020 版）
        http://www.symmap.org/static/download/V2.0/SymMap v2.0, SMHB file.xlsx
        学术使用；使用时需引用 Wu Y, et al. Nucleic Acids Res. 2019.

处理内容
--------
1. 从 Properties_Chinese（如「辛,苦,温,有小毒」）分离 性 / 味 / 毒性。
2. 药名归一：炮制前缀剥离（炙/炒/焦/煅/醋/酒/姜/蜜/生/制）+ 同物异名映射，
   使方剂中的书写形式（如「乌贼骨」「醋延胡索」）能落到 SymMap 标准名。
3. 补齐 SymMap 未收录的 3 味（神曲、谷芽、荷梗），标注 needs_review。

运行
----
    uv run --with openpyxl python etl/build_herbs.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".tmp" / "symmap_smhb.xlsx"
SYNDROMES = ROOT / "knowledge" / "syndromes.json"
OUT = ROOT / "knowledge" / "herb_properties.json"

NATURE = {"寒", "微寒", "大寒", "凉", "平", "温", "微温", "热", "大热"}
FLAVOR = {"辛", "微辛", "甘", "微甘", "苦", "微苦", "酸", "微酸",
          "涩", "微涩", "咸", "微咸", "淡", "微酸涩"}
TOXICITY = {"无毒": 0, "微毒": 1, "小毒": 1, "有小毒": 1, "有毒": 2, "大毒": 3, "有大毒": 3}
# 既非性味、也非毒性的一般性状描述词，单独留存，不计入未识别告警
OTHER_PROPERTIES = {"燥", "润", "锐", "糙", "滑"}

# 方剂书写形式 -> SymMap 标准名
SYNONYMS = {
    "乌贼骨": "海螵蛸",
    "代赭石": "赭石",
    "元胡": "延胡索",
    "六神曲": "神曲",
    "杏仁": "苦杏仁",
    "炒扁豆": "白扁豆",
    "炒白扁豆": "白扁豆",
    "炒薏苡仁": "薏苡仁",
    "煅瓦楞": "瓦楞子",
    "白蔻仁": "豆蔻",
    "竹叶": "淡竹叶",
    "芍药": "白芍",
    "酒大黄": "大黄",
    "鸡矢藤": "鸡屎藤",
    "豆豉": "淡豆豉",
    "荷叶梗": "荷梗",
    "谷麦芽": "麦芽",
    "三七粉": "三七",
    "山栀": "栀子",
    "炒山栀": "栀子",
    "莲子肉": "莲子",
    "炮附片": "附子",
    "白蜜": "蜂蜜",
}

# 炮制前缀（按长到短匹配，避免「炒白」误切）
PROCESS_PREFIXES = ["炒焦", "醋制", "酒制", "姜制", "蜜制", "清炒", "麸炒", "土炒",
                    "炙", "炒", "焦", "煅", "醋", "酒", "姜", "蜜", "生", "制", "鲜"]

# SymMap 未收录，按《中国药典》与教材补录
SUPPLEMENT = {
    "神曲": {
        "flavors": ["甘", "辛"], "nature": "温", "meridians": ["脾", "胃"],
        "herb_class": "消食药",
        "function": "消食和胃。",
        "needs_review": True,
        "source": "人工补录（SymMap 未收录）",
    },
    "谷芽": {
        "flavors": ["甘"], "nature": "温", "meridians": ["脾", "胃"],
        "herb_class": "消食药",
        "function": "消食和中，健脾开胃。",
        "needs_review": True,
        "source": "人工补录（SymMap 未收录）",
    },
    "饴糖": {
        "flavors": ["甘"], "nature": "温", "meridians": ["脾", "胃", "肺"],
        "herb_class": "补虚药",
        "function": "补脾益气，缓急止痛，润肺止咳。",
        "needs_review": True,
        "source": "人工补录（SymMap 未收录）",
    },
    "荷梗": {
        "flavors": ["苦"], "nature": "平", "meridians": ["肝", "脾", "胃"],
        "herb_class": "清热药",
        "function": "清热解暑，通气行水。",
        "needs_review": True,
        "source": "人工补录（SymMap 未收录，非药典品种）",
    },
    "五灵脂": {
        "flavors": ["甘", "苦"], "nature": "温", "meridians": ["肝"],
        "herb_class": "活血化瘀药",
        "function": "活血止痛，化瘀止血。",
        "needs_review": True,
        "source": "人工补录（SymMap 未收录）",
    },
}


def parse_properties(raw: str | None) -> dict:
    """「辛,苦,温,有小毒」-> flavors / nature / toxicity。"""
    flavors: list[str] = []
    natures: list[str] = []
    tox_labels: list[str] = []
    others: list[str] = []
    for token in re.split(r"[,，、\s]+", raw or ""):
        token = token.strip()
        if not token:
            continue
        if token in TOXICITY:
            tox_labels.append(token)
        elif token in NATURE:
            natures.append(token)
        elif token in FLAVOR:
            flavors.append(token)
        elif token in OTHER_PROPERTIES:
            others.append(token)
        else:
            # 未识别的词元保留下来供人工复核，不静默丢弃
            others.append(f"?{token}")
    level = max((TOXICITY.get(t, 0) for t in tox_labels), default=0)
    return {
        "flavors": flavors,
        "nature": natures[0] if natures else None,
        "natures_all": natures,
        "toxicity_labels": tox_labels,
        "toxicity_level": level,
        "other_properties": [t for t in others if not t.startswith("?")],
        "unparsed": [t[1:] for t in others if t.startswith("?")],
    }


def strip_process(name: str) -> str:
    for p in PROCESS_PREFIXES:
        if name.startswith(p) and len(name) > len(p):
            return name[len(p):]
    return name


def ensure_source() -> None:
    """SymMap 源文件不在版本库内，缺失时自动下载。"""
    if SRC.exists():
        return
    import urllib.request

    SRC.parent.mkdir(parents=True, exist_ok=True)
    url = "http://www.symmap.org/static/download/V2.0/SymMap%20v2.0%2C%20SMHB%20file.xlsx"
    print(f"下载 SymMap SMHB -> {SRC.relative_to(ROOT)}")
    urllib.request.urlretrieve(url, SRC)


def main() -> None:
    from openpyxl import load_workbook

    ensure_source()
    wb = load_workbook(SRC, read_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    records: list[dict] = []
    for row in rows[1:]:
        rec = dict(zip(header, row))
        name = rec.get("Chinese_name")
        if not name:
            continue
        props = parse_properties(rec.get("Properties_Chinese"))
        aliases = [
            a.strip() for a in re.split(r"[,，、;；]", rec.get("Alias") or "") if a.strip()
        ]
        records.append({
            "name": name,
            "pinyin": rec.get("Pinyin_name"),
            "latin": rec.get("Latin_name"),
            "aliases": aliases,
            "flavors": props["flavors"],
            "nature": props["nature"],
            "natures_all": props["natures_all"],
            "meridians": [m.strip() for m in re.split(r"[,，、]", rec.get("Meridians_Chinese") or "") if m.strip()],
            "herb_class": rec.get("Class_Chinese"),
            "use_part": rec.get("UsePart"),
            "toxicity_labels": props["toxicity_labels"],
            "toxicity_level": props["toxicity_level"],
            "other_properties": props["other_properties"],
            "is_toxic": props["toxicity_level"] > 0,
            "suppressed_in_symmap": bool(rec.get("Suppress")),
            "source": "SymMap v2.0 SMHB",
        })
        if props["unparsed"]:
            records[-1]["unparsed_property_tokens"] = props["unparsed"]

    for name, extra in SUPPLEMENT.items():
        records.append({
            "name": name,
            "pinyin": None,
            "latin": None,
            "aliases": [],
            "flavors": extra["flavors"],
            "nature": extra["nature"],
            "natures_all": [extra["nature"]],
            "meridians": extra["meridians"],
            "herb_class": extra["herb_class"],
            "use_part": None,
            "toxicity_labels": [],
            "toxicity_level": 0,
            "is_toxic": False,
            "suppressed_in_symmap": False,
            "function": extra["function"],
            "source": extra["source"],
            "needs_review": extra["needs_review"],
        })

    # 索引：标准名 + 别名 + 炮制剥离名
    by_name: dict[str, str] = {}
    for r in records:
        by_name.setdefault(r["name"], r["name"])
        for a in r["aliases"]:
            by_name.setdefault(a, r["name"])

    def resolve(herb: str) -> tuple[str | None, str]:
        if herb in by_name:
            return by_name[herb], "exact_or_alias"
        if herb in SYNONYMS and SYNONYMS[herb] in by_name:
            return SYNONYMS[herb], "synonym"
        base = strip_process(herb)
        if base in by_name:
            return by_name[base], "strip_process"
        if base in SYNONYMS and SYNONYMS[base] in by_name:
            return SYNONYMS[base], "strip_process+synonym"
        return None, "unresolved"

    # 覆盖率：方剂实际用到的药材
    sm = json.loads(SYNDROMES.read_text(encoding="utf-8"))
    needed: set[str] = set()
    for syn in sm["syndromes"]:
        for f in syn["formulas"]:
            needed.update(f.get("composition") or [])
            for m in f.get("modifications") or []:
                needed.update(m.get("add") or [])

    non_herb = {"枳实总黄酮提取物"}
    coverage: list[dict] = []
    unresolved: list[str] = []
    name_resolution: dict[str, str] = {}
    for herb in sorted(needed):
        if herb in non_herb:
            coverage.append({"formula_name": herb, "resolved": None,
                             "method": "not_a_herb", "note": "提取物，非药材"})
            continue
        target, method = resolve(herb)
        coverage.append({"formula_name": herb, "resolved": target, "method": method})
        if target is None:
            unresolved.append(herb)
        else:
            name_resolution[herb] = target

    # 归一表额外收录常见炮制/异名写法，供安全校验层统一使用
    for raw, canon in SYNONYMS.items():
        if canon in by_name:
            name_resolution.setdefault(raw, by_name[canon])
    for p in PROCESS_PREFIXES:
        for canon in list({r["name"] for r in records}):
            name_resolution.setdefault(p + canon, canon)
    EXTRA_NORMALIZATION = {
        "制附子": "附子", "官桂": "肉桂", "桂皮": "肉桂", "丹皮": "牡丹皮",
        "代赭石": "赭石", "芍药": "白芍", "公丁香": "丁香", "醋三棱": "三棱",
        "牙硝": "芒硝", "朴硝": "芒硝", "硫磺": "硫黄",
        "黑牵牛": "牵牛子", "白牵牛": "牵牛子", "生晒参": "人参",
        "石脂": "赤石脂", "贝母": "川贝母", "沙参": "南沙参",
        "炒白术": "白术", "炒白扁豆": "白扁豆", "炒薏苡仁": "薏苡仁",
        "醋延胡索": "延胡索", "醋香附": "香附", "酒大黄": "大黄",
        "鸡矢藤": "鸡屎藤", "六神曲": "神曲", "焦神曲": "神曲",
        "焦山楂": "山楂", "焦麦芽": "麦芽", "煅瓦楞": "瓦楞子",
        "白蔻仁": "豆蔻", "竹叶": "淡竹叶", "豆豉": "淡豆豉",
        "乌贼骨": "海螵蛸", "杏仁": "苦杏仁", "元胡": "延胡索",
        "荷叶梗": "荷梗", "谷麦芽": "麦芽",
    }
    for raw, canon in EXTRA_NORMALIZATION.items():
        if canon in by_name:
            name_resolution.setdefault(raw, by_name[canon])

    payload = {
        "version": "0.1.0",
        "generated_by": "etl/build_herbs.py",
        "source": {
            "name": "SymMap v2.0 SMHB",
            "url": "http://www.symmap.org/download",
            "coverage": "698 味，源自《中国药典》2015/2020 版",
            "license": "学术使用（academic use only）",
            "citation": "Wu Y, et al. SymMap: an integrative database of traditional Chinese medicine. Nucleic Acids Res. 2019.",
            "note": "本文件仅用于辨证与安全校验，不对外提供商业分发。",
        },
        "toxicity_legend": {"0": "无毒", "1": "小毒/微毒", "2": "有毒", "3": "大毒"},
        "counts": {
            "total": len(records),
            "toxic": sum(1 for r in records if r["is_toxic"]),
        },
        "formula_coverage": {
            "needed": len(needed),
            "resolved": len([c for c in coverage if c["resolved"]]),
            "unresolved": unresolved,
            "detail": coverage,
        },
        "name_resolution": dict(sorted(name_resolution.items())),
        "herbs": records,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"写入 {OUT.relative_to(ROOT)}")
    print(f"  药材 {len(records)} 味（有毒 {payload['counts']['toxic']} 味）")
    print(f"  方剂用名 {len(needed)} 个，解析成功 {payload['formula_coverage']['resolved']} 个")
    if unresolved:
        print(f"  未解析 {len(unresolved)} 个：{unresolved}")
    unparsed = [r for r in records if r.get("unparsed_property_tokens")]
    if unparsed:
        print(f"  性味词元未识别 {len(unparsed)} 味（已保留原文）")


if __name__ == "__main__":
    main()
