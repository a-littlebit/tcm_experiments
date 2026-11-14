"""构建古籍同类方静态索引（离线侧，需 conda py310 + GPU）。

    D:/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_index.py

设计见 docs/superpowers/specs/2026-11-14-ancient-retrieval-index-design.md。

三路打分（全部为打分，不作硬过滤）：
    score = 0.35·s_sem + 0.25·s_lex + 0.25·s_comp + 0.15·authority

- s_sem  : bge-small-zh-v1.5 编码「证型标签串」与「方功效段」，cosine
- s_lex  : 池内 BM25，terms = 治法词 + 症候词 + L1 的 l2 古籍同义词
- s_comp : 候选方组成（药名归一）与 syndromes.json 指南方组成的 Jaccard 最大值

产物 .cache/ancient_index.json（不入库、可重建），含三个源文件的内容哈希版本戳。
本脚本不依赖 agent 包，标准库 + numpy + sentence-transformers 即可运行。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNDROMES = ROOT / "knowledge" / "syndromes.json"
L1 = ROOT / "knowledge" / "l1_symptoms.json"
HERBS = ROOT / "knowledge" / "herb_properties.json"
MAP = ROOT / "knowledge" / "syndrome_function_map.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"
OUT = ROOT / ".cache" / "ancient_index.json"

W_SEM, W_LEX, W_COMP, W_AUTH = 0.35, 0.25, 0.25, 0.15
# 每证型落盘候选数。20 时全库仅覆盖 225 首（1.07%）；100 时覆盖 612 首
# （占准入池 33.4%、全库 2.92%，文件约 2.4 MB）。索引是纯文件、在线零依赖
# 查表，文件体积不是瓶颈；后续迁知识图谱或接其他在线检索路径时，这些候选
# 连同三路分数即构成现成的「证型—方剂」边集。用 --top-n 可继续放大
# （200 → 859 首 / 4.7 MB），无需改架构。
TOP_N = 100
K1, B = 1.2, 0.75
MIN_HERBS = 3
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 准入词表：脾胃主治症候。与映射表分开，避免把「准入」和「打分」耦合。
ADMISSION_TERMS = [
    "脾胃", "胃脘", "心下痞", "不思饮食", "纳呆", "呕吐", "呃逆", "反酸",
    "泄泻", "便溏", "便秘", "肠鸣", "腹胀", "腹痛", "嗳气", "嘈杂",
    "吞酸", "痞满", "饮食不进", "胸膈",
]

# 现代剂型与药酒/食疗方不适合作为「古籍同类方」。微丸、丸剂中的现代中成药名
# 用 MODERN_NAME 单独挡（古方丸剂如附子理中丸、麻子仁丸仍保留）。
MODERN_FORM = re.compile(
    r"(合剂|片|胶囊|颗粒|口服液|注射液|软胶囊|滴丸|微丸|喷雾剂|冲剂)$"
)
FOOD_FORM = re.compile(r"(粥|羹|糊|露|茶|糕|饼|面|饭|馒头|酒|饮子?)$")
MODERN_NAME = re.compile(r"(胃灵|胃康|胃乐|健胃消食|开胃健脾|复方|胶囊|颗粒)")

# 现代中成药：功效用「用于…/适用于…」且用法含「口服/一次/一日/水蜜丸」等。
# 实测全库 467 首（2.2%），其现代规范语与映射表术语词面高度重合，BM25 会系统性
# 偏爱（第一轮标注占 top5 的 18.3%），但它们不是「古籍同类方」。准入阶段挡掉。
MODERN_FUNC = re.compile(r"用于|适用于|具有.{0,6}作用")
MODERN_USAGE = re.compile(r"口服|一次|一日|每日|每服|水蜜丸|大蜜丸|规格|批准文号")
# 古方功效段用「治…/主…」引导；现代说明书没有。有引导词时即使出现
# 「现用于/用于…见有」也是古方（如麻子仁丸、甘露消毒丹、金铃子散），不误杀。
CLASSIC_LEAD = re.compile(r"治|主|主治|主之")

# 明显的非脾胃科属：妇科调经、眼科、疮疡、瘟疫等。这类方会因「口干/心烦/胁痛」
# 等泛症候被向量拉近，需排除。
OTHER_DEPT = re.compile(
    r"(经行|月经|带下|胎动|妊娠|产后|雀目|眼目|目赤|目昏|疮疡|痈疽|"
    r"痔疮|痔漏|鹅掌风|癣|疹|痘|惊风|搐搦|瘟疫|时行|疟疾|疟|跌打|骨折|"
    r"金疮|汤火|烧伤|喉痹|乳痈|瘰疬|麻风|杨梅疮)"
)

DOSAGE_TAIL = re.compile(
    r"[\s\d\.．,，]*[0-9０-９一二三四五六七八九十百半]+[\s\.．]*"
    r"(g|G|克|千克|两|钱|分|厘|斤|升|合|枚|片|个|只|具|条|寸|ml|毫升|撮|握|斗|升许)+.*$"
)
PAREN = re.compile(r"[（(][^）)]*[）)]")
SPLIT = re.compile(r"[、，,；;。\s]+")


def parse_composition(raw: str) -> list[str]:
    text = PAREN.sub("", raw or "")
    out: list[str] = []
    for chunk in SPLIT.split(text):
        name = DOSAGE_TAIL.sub("", chunk).strip(" 　.。")
        if not name or not (2 <= len(name) <= 8) or name in out:
            continue
        out.append(name)
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_pool(docs: list[dict], anchors: set[str] | None = None) -> list[int]:
    """准入池 = 脾胃主治症候词命中 ∪ 人工标注的 anchors。

    anchors 是人工核对过的同类方，功效段可能完全不写脾胃词
    （如「增液麻仁汤：滋阴泻热，增液润肠」），若不强制纳入会系统性漏掉
    阴虚肠燥、脾虚湿热等证型真正对证的方。见规格 §7.2。
    """
    anchors = anchors or set()
    out = []
    for i, d in enumerate(docs):
        f = d["function"] or ""
        is_anchor = d["name"] in anchors
        if not is_anchor and not any(t in f for t in ADMISSION_TERMS):
            continue
        if (MODERN_FORM.search(d["name"]) or FOOD_FORM.search(d["name"])
                or MODERN_NAME.search(d["name"])):
            continue
        usage = d["usage"] or ""
        # 现代中成药：功效与用法均为现代规范语，且无「治/主」古籍引导词
        if (MODERN_FUNC.search(f) and MODERN_USAGE.search(usage)
                and not CLASSIC_LEAD.search(f)):
            continue
        # 明显的非脾胃科属（anchors 已人工核对，豁免）
        if not is_anchor and OTHER_DEPT.search(f):
            continue
        if len(parse_composition(d["composition_raw"])) < MIN_HERBS:
            continue
        out.append(i)
    return out


def query_terms(entry: dict, l1_atoms: list[dict]) -> tuple[list[str], list[str]]:
    """返回 (全部查询词, 治法词)。

    第二轮标注发现：早期版本把命中的 L1 原子的全部 l2_expansions 都加进来，
    查询词膨胀到 42~61 个，治法词只占 1~2 个，所有证型的标签串趋同，
    虚寒证与湿热证召回同一批方。现在收紧为：
    - l2 扩展只取与该证型症候词**精确关联**的原子，且每个原子最多 2 个
    - 治法词单独返回，在 BM25 中重复计入以提高方向判别力（不是负向过滤）
    """
    treat = [t.strip() for t in entry["treatment"] if len(t.strip()) >= 2]
    man = [m.strip() for m in entry["manifestations"] if len(m.strip()) >= 2]
    terms = list(treat) + list(man)
    probe_set = set(man)
    for atom in l1_atoms:
        probes = ([atom["name"]] + list(atom.get("colloquial") or [])
                  + list(atom.get("l2_expansions") or []))
        if not any(p and p in probe_set for p in probes):
            continue
        # 只取前 2 个古籍同义词，避免泛词淹没治法方向
        terms.extend((atom.get("l2_expansions") or [])[:2])
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out, treat


def bm25_scores(terms: list[str], texts: list[str]) -> tuple[list[float], list[list[str]]]:
    """池内 BM25，返回 (分数, 每篇命中的词)。中文不分词，词项本身是复合词。"""
    n = len(texts)
    lens = [len(t) for t in texts]
    avgdl = sum(lens) / n if n else 1.0
    scores = [0.0] * n
    matched: list[list[str]] = [[] for _ in range(n)]

    for term in terms:
        if len(term) < 2:
            continue
        tf = [t.count(term) for t in texts]
        df = sum(1 for x in tf if x)
        if not df:
            continue
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        for i, f in enumerate(tf):
            if not f:
                continue
            denom = f + K1 * (1 - B + B * lens[i] / avgdl)
            scores[i] += idf * (f * (K1 + 1)) / denom
            matched[i].append(term)
    return scores, matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--w-sem", type=float, default=W_SEM)
    ap.add_argument("--w-lex", type=float, default=W_LEX)
    ap.add_argument("--w-comp", type=float, default=W_COMP)
    ap.add_argument("--w-auth", type=float, default=W_AUTH)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    syn_doc = load_json(SYNDROMES)
    l1_doc = load_json(L1)
    herb_doc = load_json(HERBS)
    map_doc = load_json(MAP)
    canon_map: dict[str, str] = herb_doc["name_resolution"]
    docs = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]

    all_anchors = {a for e in map_doc["syndromes"] for a in (e.get("anchors") or [])}
    pool = build_pool(docs, all_anchors)
    print(f"准入池 {len(pool)} / {len(docs)} 首（含 anchors 强制纳入 "
          f"{len(all_anchors & {docs[i]['name'] for i in pool})} 首）")

    # 组成（药名归一），用于 s_comp
    def canon(names: list[str]) -> set[str]:
        return {canon_map.get(n, n) for n in names}

    comps = [canon(parse_composition(docs[i]["composition_raw"])) for i in pool]
    texts = [f"{docs[i]['name']} {docs[i]['function']} {docs[i]['composition_raw']}" for i in pool]
    func_texts = [docs[i]["function"] or "" for i in pool]

    # 组成锚点 = 指南方权威组成（来自 syndromes.json）+ 映射表 anchors 的库中组成。
    # anchors 须通过与指南方的一致性校验，自动挡掉同名异方（实测 11/19 不一致）。
    by_name = {d["name"]: d for d in docs}
    guide: dict[str, list[set[str]]] = {}
    anchor_added = 0
    anchor_skipped: list[str] = []
    for e in map_doc["syndromes"]:
        sid = e["syndrome_id"]
        base = [
            canon(f["composition"])
            for f in next(s for s in syn_doc["syndromes"] if s["id"] == sid)["formulas"]
            if f.get("type") == "汤剂" and f.get("enabled", True) and f.get("composition")
        ]
        for name in e.get("anchors") or []:
            d = by_name.get(name)
            if not d:
                continue
            c = canon(parse_composition(d["composition_raw"]))
            if not c:
                continue
            best = max((len(c & g) / len(c | g) for g in base), default=0.0)
            if best < 0.30:
                anchor_skipped.append(f"{sid}:{name}({best:.2f})")
                continue
            base.append(c)
            anchor_added += 1
        guide[sid] = base
    print(f"组成锚点：加入 {anchor_added} 个同类方，排除同名异方 {len(anchor_skipped)} 个")

    print(f"加载模型 {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME, device=args.device)

    # 语义查询：证型标签串 + 锚点方名（锚点仅作语义提示，不用库中功效段）
    queries: dict[str, str] = {}
    for e in map_doc["syndromes"]:
        label = "，".join(e["treatment"] + e["manifestations"])
        queries[e["syndrome_id"]] = f"{e['name']}。治法：{'、'.join(e['treatment'])}。主治：{label}。"

    q_ids = list(queries)
    q_emb = model.encode([queries[k] for k in q_ids], normalize_embeddings=True,
                         batch_size=16, show_progress_bar=False)
    d_emb = model.encode(func_texts, normalize_embeddings=True,
                         batch_size=128, show_progress_bar=False)
    sim = q_emb @ d_emb.T          # (23, pool)
    print(f"语义矩阵 {sim.shape}，完成")

    index: dict = {
        "version": "1.0",
        "model": MODEL_NAME,
        "weights": {"sem": args.w_sem, "lex": args.w_lex, "comp": args.w_comp, "auth": args.w_auth},
        "top_n": args.top_n,
        "pool_size": len(pool),
        "source_hashes": {
            "syndromes": digest(SYNDROMES), "l1_symptoms": digest(L1),
            "herb_properties": digest(HERBS), "syndrome_function_map": digest(MAP),
            "corpus": digest(CORPUS),
            # 构建脚本本身也要进版本戳：改权重/准入规则后不重建索引会被判过期
            "builder": digest(Path(__file__)),
        },
        "syndromes": {},
    }

    for qi, sid in enumerate(q_ids):
        entry = next(e for e in map_doc["syndromes"] if e["syndrome_id"] == sid)
        terms, treat = query_terms(entry, l1_doc["symptoms"])
        # 治法词重复计入：让方向（清热化湿 / 温中散寒）有判别力，
        # 否则所有证型都靠「脾胃、便溏、纳呆」这类共有症候打分，互相撞车。
        lex, hits = bm25_scores(terms + treat * 3, texts)
        lex_max = max(lex) or 1.0

        sem = sim[qi]
        # 不做池内 min-max 拉伸：那会把「最不坏」的无关方强制拉到 1.0。
        # 固定区间取自实测原始余弦分布（23 证型 × 300 首样本）：
        # min≈0.48 / p10≈0.60 / p50≈0.69 / p90≈0.77 / max≈0.89。
        # 取 0.60~0.82，使中位方约 0.4、头部方接近 1，低分方保持低分。
        sem_lo, sem_hi = 0.60, 0.82

        gcomps = guide.get(sid, [])
        scored: list[tuple[float, int, dict]] = []
        for j in range(len(pool)):
            c = comps[j]
            jac = max((len(c & g) / len(c | g) for g in gcomps), default=0.0) if c else 0.0
            s_sem = min(1.0, max(0.0, (float(sem[j]) - sem_lo) / (sem_hi - sem_lo)))
            s_lex = lex[j] / lex_max
            auth = float(docs[pool[j]].get("authority") or 0.6)
            total = (args.w_sem * s_sem + args.w_lex * s_lex
                     + args.w_comp * jac + args.w_auth * auth)
            scored.append((total, j, {"sem": s_sem, "lex": s_lex, "comp": jac, "auth": auth}))

        scored.sort(key=lambda x: -x[0])
        items = []
        for total, j, parts in scored[:args.top_n]:
            d = docs[pool[j]]
            comp = parse_composition(d["composition_raw"])
            reasons = []
            if parts["comp"] >= 0.30:
                best_g, best_j = None, 0.0
                for g in gcomps:
                    cc = canon(comp)
                    v = len(cc & g) / len(cc | g) if (cc | g) else 0.0
                    if v > best_j:
                        best_g, best_j = g, v
                if best_g:
                    reasons.append(f"与指南方组成重叠 {len(canon(comp) & best_g)}/{len(best_g)}")
            if parts["sem"] >= 0.55:
                reasons.append(f"功效段语义相近（{(d['function'] or '')[:24]}）")
            if hits[j]:
                reasons.append("命中标签：" + "、".join(hits[j][:5]))
            if not reasons:
                reasons.append("综合得分靠前（来源权威度 " + f"{parts['auth']:.2f}）")
            items.append({
                "name": d["name"],
                "composition": comp,
                "source": d.get("source", ""),
                "usage": d.get("usage", ""),
                "authority": parts["auth"],
                "function": func_texts[j],
                "scores": {k: round(v, 4) for k, v in parts.items()},
                "total": round(total, 4),
                "reasons": reasons,
            })
        index["syndromes"][sid] = {
            "name": entry["name"],
            "query_terms": len(terms),
            "candidates": items,
        }
        print(f"  {sid} {entry['name'][:12]:<12} 查询词 {len(terms):3d} | top1: {items[0]['name']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    size = OUT.stat().st_size / 1024
    print(f"\n已写入 {OUT.relative_to(ROOT)}  {size:.0f} KB")
    print("版本戳:", index["source_hashes"])


if __name__ == "__main__":
    main()
