"""第五轮重标（2026-11-14 准入 + 融合改造后）。

语素化打分、方向冲突扣分、候选门槛收紧与两跳原型融合修复后，index 侧 top5
候选变化 95 条；bm25 侧不受索引改动影响，0 条需重判。第四轮冻结版存档于
eval/ancient_relevance_round4.jsonl，仍命中的按原判读复用。

    uv run python eval/relabel_round5.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL_FILE = ROOT / "eval" / "label_relevance.py"
ROUND4 = ROOT / "eval" / "ancient_relevance_round4.jsonl"

LABEL_TEXT = {"贴切": "A", "勉强": "B", "无关": "C"}

# 判读：键 = "impl:syndrome_id:rank:方名"，值 = (标签码, 理由码)
# 理由码：S 治法方向与证型一致且主治吻合 / T 同类方但侧重不同 /
#          P 部分治法吻合 / D 治法方向相反 / O 明显他科
NEW_JUDGMENTS: dict[str, tuple[str, str]] = {
    # S-01 寒热错杂（辛开苦降、和胃开痞）
    "index:S-01:1:黄连白芍汤": ("A", "S"), "index:S-01:2:半夏泻心汤": ("A", "S"),
    "index:S-01:3:生姜泻心汤": ("A", "S"), "index:S-01:4:乌梅丸": ("C", "D"),
    "index:S-01:5:甘草泻心汤": ("A", "S"),
    # S-02 脾虚气滞（健脾和胃、理气消胀）
    "index:S-02:1:香砂六君子汤": ("A", "S"), "index:S-02:2:四君子汤": ("A", "S"),
    "index:S-02:3:加减平胃散": ("A", "S"), "index:S-02:4:顾母理脏汤": ("A", "S"),
    "index:S-02:5:香砂六君子丸": ("A", "S"),
    # S-03 肝胃不和（理气解郁、和胃降逆）
    "index:S-03:2:四花解郁汤": ("A", "S"), "index:S-03:3:温胆汤": ("B", "T"),
    "index:S-03:4:调肝舒筋软坚丸": ("B", "T"), "index:S-03:5:疏肝和胃汤": ("A", "S"),
    # S-04 脾胃湿热（清热化湿、理气和中）
    "index:S-04:1:藿朴夏苓汤": ("A", "S"), "index:S-04:3:一加减正气散": ("A", "S"),
    "index:S-04:4:柴胡达原饮": ("B", "T"),
    # S-05 脾胃虚寒（健脾和胃、温中散寒）
    "index:S-05:1:理中化痰丸": ("A", "S"), "index:S-05:2:附子理中丸": ("A", "S"),
    "index:S-05:3:芪附汤": ("B", "P"), "index:S-05:4:平胃地榆汤": ("B", "P"),
    "index:S-05:5:理中丸": ("A", "S"),
    # S-06 肝胃郁热（疏肝泄热和胃）
    "index:S-06:2:左金丸": ("A", "S"), "index:S-06:4:金铃子散": ("A", "S"),
    "index:S-06:5:疏肝和胃汤": ("C", "D"),
    # S-07 脾胃气虚（健脾益气、和胃止痛）
    "index:S-07:2:香砂六君子丸": ("A", "S"), "index:S-07:3:经验健脾丸": ("A", "S"),
    "index:S-07:4:芪芍芨草汤": ("A", "S"), "index:S-07:5:补元复胃汤": ("A", "S"),
    # S-08 胃阴不足（养阴生津、益胃和中）
    "index:S-08:1:一贯煎": ("A", "S"), "index:S-08:2:玉泉丸": ("A", "S"),
    "index:S-08:3:生脉散": ("A", "S"), "index:S-08:4:加减生脉散": ("A", "S"),
    # S-09 胃络瘀阻（活血通络、理气化瘀）
    "index:S-09:1:疏肝解郁活血汤": ("A", "S"), "index:S-09:3:和营通络汤": ("A", "S"),
    "index:S-09:4:加味瓜蒌汤": ("A", "S"), "index:S-09:5:除痹逐瘀汤": ("A", "S"),
    # S-10 胆火上逆（清化胆热、降气和胃）
    "index:S-10:1:黄连温胆汤": ("B", "T"), "index:S-10:2:温胆汤": ("A", "S"),
    "index:S-10:3:橘皮茯苓丸": ("B", "T"), "index:S-10:4:生姜汤": ("B", "T"),
    "index:S-10:5:和胃圆": ("B", "T"),
    # S-11 气郁痰阻（行气开郁、降逆化痰）
    "index:S-11:1:四七汤": ("A", "S"), "index:S-11:2:半夏厚朴汤": ("A", "S"),
    "index:S-11:3:四花解郁汤": ("A", "S"), "index:S-11:4:健脾化痰开郁行气丸": ("B", "T"),
    "index:S-11:5:越鞠保和丸": ("A", "S"),
    # S-12 胸阳不振（通阳宣痹、降气化痰）
    "index:S-12:2:栝楼薤白白酒汤": ("A", "S"), "index:S-12:3:桑白皮汤": ("C", "O"),
    "index:S-12:4:麻杏二三汤": ("B", "P"), "index:S-12:5:小陷胸汤": ("B", "T"),
    # S-13 中虚气逆（益气健脾、和胃降逆）
    "index:S-13:2:参苓白术散": ("A", "S"), "index:S-13:4:紫沉丸": ("A", "S"),
    "index:S-13:5:经验健脾丸": ("A", "S"),
    # S-14 脾虚湿热（清化湿热、健脾和胃）
    "index:S-14:1:解毒清肠汤": ("A", "S"), "index:S-14:2:健脾除湿汤": ("A", "S"),
    "index:S-14:3:参苓白术散": ("B", "T"), "index:S-14:4:乙肝解毒汤": ("B", "T"),
    "index:S-14:5:香砂六君子丸": ("B", "T"),
    # S-15 肝郁脾虚（抑肝扶脾）
    "index:S-15:1:痛泻要方": ("A", "S"), "index:S-15:2:白术丸": ("B", "T"),
    "index:S-15:3:逍遥散": ("A", "S"), "index:S-15:4:抑肝散": ("A", "S"),
    # S-16 脾虚湿盛（健脾化湿）
    "index:S-16:3:益肾健脾汤": ("B", "P"), "index:S-16:4:藿朴三仁汤": ("A", "S"),
    "index:S-16:5:参苓白术散": ("A", "S"),
    # S-17 脾肾阳虚泄泻（温补脾肾）
    "index:S-17:1:附子理中丸": ("A", "S"), "index:S-17:4:并补两天丸": ("A", "S"),
    "index:S-17:5:党苓姜根汤": ("B", "T"),
    # S-18 大肠湿热（清热利湿）
    "index:S-18:2:蒲灰散": ("B", "T"), "index:S-18:3:金蒲汤": ("A", "S"),
    "index:S-18:4:黄芩滑石汤": ("A", "S"), "index:S-18:5:清热解毒利湿汤": ("B", "T"),
    # S-19 肝郁气滞（疏肝理气、行气导滞）
    "index:S-19:1:六磨汤": ("B", "T"), "index:S-19:2:六君子汤": ("C", "D"),
    "index:S-19:3:解肝煎": ("A", "S"), "index:S-19:4:加减漏芦汤": ("B", "T"),
    "index:S-19:5:一贯煎": ("A", "S"),
    # S-20 大肠燥热（清肠泄热、润肠通便）
    "index:S-20:3:脾约麻仁圆": ("A", "S"), "index:S-20:4:梅仁汤": ("B", "T"),
    "index:S-20:5:五仁润肠丸": ("A", "S"),
    # S-21 阴虚肠燥（滋阴泻热、润肠通便）
    "index:S-21:1:增液麻仁汤": ("A", "S"), "index:S-21:2:麻子仁丸": ("B", "T"),
    "index:S-21:3:新加黄龙汤": ("A", "S"), "index:S-21:4:增液承气汤": ("A", "S"),
    "index:S-21:5:梅仁汤": ("B", "T"),
    # S-22 脾肾阳虚便秘（温肾润肠通便）
    "index:S-22:2:麻子仁丸": ("C", "D"), "index:S-22:3:冷秘汤": ("A", "S"),
    "index:S-22:4:梅仁汤": ("C", "D"), "index:S-22:5:五仁润肠丸": ("C", "D"),
    # S-23 肺脾气虚（补气润肠通便）
    "index:S-23:1:麻子仁丸": ("B", "T"), "index:S-23:2:冷秘汤": ("B", "T"),
    "index:S-23:3:黄耆汤": ("A", "S"), "index:S-23:4:济川煎": ("B", "T"),
    "index:S-23:5:梅仁汤": ("B", "T"),
}


def main() -> None:
    new_rows = [json.loads(l) for l in
                (ROOT / "eval" / "ancient_relevance.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
    old_rows = [json.loads(l) for l in ROUND4.read_text(encoding="utf-8").splitlines()
                if l.strip()]
    old_by_key = {(o["impl"], o["syndrome_id"], o["rank"], o["formula"]): o
                  for o in old_rows}

    resolved: dict[tuple[str, str, int], tuple[str, str]] = {}
    reused = 0
    for r in new_rows:
        key = (r["impl"], r["syndrome_id"], r["rank"])
        full = f"{r['impl']}:{r['syndrome_id']}:{r['rank']}:{r['formula']}"
        if full in NEW_JUDGMENTS:
            resolved[key] = NEW_JUDGMENTS[full]
            continue
        o = old_by_key.get((r["impl"], r["syndrome_id"], r["rank"], r["formula"]))
        if o and o.get("label"):
            resolved[key] = (LABEL_TEXT[o["label"]], o["reason_code"])
            reused += 1
        else:
            raise SystemExit(f"缺判读: {full}")
    print(f"第五轮新判读 {len(NEW_JUDGMENTS)} 条，复用第四轮 {reused} 条")

    def table(impl: str) -> tuple[dict[str, str], dict[str, str]]:
        labels, reasons = {}, {}
        for sid in sorted({r["syndrome_id"] for r in new_rows}):
            ls, rs = [], []
            for rank in range(1, 6):
                code, why = resolved[(impl, sid, rank)]
                ls.append(code)
                rs.append(why)
            labels[sid] = "".join(ls)
            reasons[sid] = "|".join(rs)
        return labels, reasons

    il, ir = table("index")
    bl, br = table("bm25")

    def fmt(name: str, d: dict[str, str]) -> str:
        body = "\n".join(f'    "{k}": "{v}",' for k, v in d.items())
        return f"{name} = {{\n{body}\n}}"

    src = LABEL_FILE.read_text(encoding="utf-8")
    src = re.sub(r"INDEX_LABELS = \{.*?\n\}", fmt("INDEX_LABELS", il), src, flags=re.S)
    src = re.sub(r"INDEX_REASONS = \{.*?\n\}", fmt("INDEX_REASONS", ir), src, flags=re.S)
    src = re.sub(r"BM25_LABELS = \{.*?\n\}", fmt("BM25_LABELS", bl), src, flags=re.S)
    src = re.sub(r"BM25_REASONS = \{.*?\n\}", fmt("BM25_REASONS", br), src, flags=re.S)
    src = re.sub(r"ROUND2_OVERRIDE = \{.*?\n\}",
                 "ROUND2_OVERRIDE = {\n    # 第三~五轮已重判全部 230 条，补轮覆盖表清空\n}",
                 src, flags=re.S)
    LABEL_FILE.write_text(src, encoding="utf-8")
    print(f"已更新 {LABEL_FILE.name}")


if __name__ == "__main__":
    main()
