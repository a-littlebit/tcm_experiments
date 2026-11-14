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
LEXEMES = ROOT / "knowledge" / "treatment_lexemes.json"
CORPUS = ROOT / ".cache" / "corpus.jsonl"
OUT = ROOT / ".cache" / "ancient_index.json"

W_SEM, W_LEX, W_COMP, W_AUTH = 0.35, 0.25, 0.25, 0.15
# 证据分门槛：evidence = W_LEX·lex + W_COMP·comp，低于此值不进候选。
# MATCHES 边只建在证据分之上，弱关系不再混进图谱（见设计规格 §3.2、§3.4）。
EVIDENCE_MIN = 0.05
# 词面通道改命中计数后的归一上限（命中 6 个词满分，治法词按 3 计权）
LEX_CAP = 18.0
# 两跳原型融合权重：sem = α·原始余弦 + (1-α)·原型相似度。
# α=1 退化为单跳；α=0 完全由原型决定。取 0.6 让原始余弦主导、
# 原型只在措辞差异大时起补充作用（见下方 raw_sem 处的说明）。
SEM_PROTO_ALPHA = 0.6
# 两跳原型：anchor 功效段与证型标签串的相似度下限，低于此值的 anchor 不作原型
# （库里部分 anchor 是同名异方，其功效段属于另一个方，会污染原型）
PROTO_MIN = 0.60
# 语义绝对区间。原先 [0.60, 0.82] 的硬截断会把余弦 <0.60 的方一律压成 0，
# 使同名异方从"排后面"恶化为"排最后"；下限放宽到 0.50 并保留平滑截断。
SEM_LO, SEM_HI = 0.50, 0.85
# 背景分权重：total = evidence + CTX_WEIGHT × context。
# 1.0 表示背景分与证据分等权；实测等权时，组成完全相同（comp=1.00）的方
# 仍被"语义高"的方压到 23~74 位，故默认让证据分主导。
CTX_WEIGHT = 0.6
# 每证型落盘候选数。20 时全库仅覆盖 225 首（1.07%）；100 时覆盖 612 首
# （占准入池 33.4%、全库 2.92%，文件约 2.4 MB）。索引是纯文件、在线零依赖
# 查表，文件体积不是瓶颈；后续迁知识图谱或接其他在线检索路径时，这些候选
# 连同三路分数即构成现成的「证型—方剂」边集。用 --top-n 可继续放大
# （200 → 859 首 / 4.7 MB），无需改架构。
TOP_N = 100
K1, B = 1.2, 0.75
# 药味门槛：3 → 2。原值会挡掉《金匮》三味方等小方（大黄附子汤、芍药枳术丸、
# 枳术丸），实测 8 个人工确认的同类方因此进不了池。
MIN_HERBS = 2
# 候选门槛（与打分同源的三选一，见 build_candidates）：组成重叠下限与语义余弦下限。
COMP_MIN = 0.25
SEM_GATE = 0.70
# 强映射门槛：evidence（词面 + 组成）达到此值才算「真映射」，低于此值只是候选。
# 图谱侧据此建两类关系：TCM_MATCHES（强映射）与 TCM_CANDIDATE_FOR（候选），
# 使「匹配关系」与「候选池成员」语义分离（见设计规格 §3.4）。
STRONG_MIN = 0.10
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 【已停用】旧准入词表：20 个现代症候词做子串匹配。
# 2026-11-14 起准入层不再用它做域判定。实测（eval/admission_experiment.py）：
# 它拦掉 17,983 首（占全库 86%），而对控噪零贡献——取消后准入池从 1,830 扩到
# 11,900，他科方在 top5 的占比纹丝不动（2.6%）。相关度判定改由与打分同源的
# 信号承担，见 build_candidates。保留常量仅供 eval/verify_admission.py
# 对照历史口径。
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
# 食疗方名只保留高置信后缀。原式含单字「饮|露|茶|面」，会把以「饮」结尾的
# 经典方剂名一并误杀（丹参饮、柴胡达原饮、十味香薷饮、藿香脾饮…实测 293 首）。
# 取舍原则：宁可漏进少数食疗方（它们只是多一个低分候选），不可误杀方剂。
FOOD_FORM = re.compile(r"(粥|羹|糊|糕|饼|饭|馒头|酒)$")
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
# 「疟」原来是单字，把「太阴脾疟」「痰疟」这类中焦湿热方与「疟疾」传染病一并
# 排除（黄连白芍汤因此误杀，人卫版《温病条辨》评注明确其为"辛开苦降的泻心汤
# 类方"）。改为词组，并把中焦湿热相关的疟类列入豁免。
OTHER_DEPT = re.compile(
    r"(经行|月经|带下|胎动|妊娠|产后|雀目|眼目|目赤|目昏|疮疡|痈疽|"
    r"痔疮|痔漏|鹅掌风|癣|疹|痘|惊风|搐搦|瘟疫|时行|疟疾|正疟|温疟|瘴疟|"
    r"跌打|骨折|金疮|汤火|烧伤|喉痹|乳痈|瘰疬|麻风|杨梅疮)"
)
OTHER_DEPT_EXEMPT = re.compile(r"(脾疟|痰疟|湿疟|疟母)")

DOSAGE_TAIL = re.compile(
    r"[\s\d\.．,，]*[0-9０-９一二三四五六七八九十百半]+[\s\.．]*"
    r"(g|G|克|千克|两|钱|分|厘|斤|升|合|枚|片|个|只|具|条|寸|ml|毫升|撮|握|斗|升许)+.*$"
)
PAREN = re.compile(r"[（(][^）)]*[）)]")
SPLIT = re.compile(r"[、，,；;。\s]+")
# 组成段里的非药名成分（被括号切出后单独成段，或粘在药名尾部）
COMPOSITION_STOP = re.compile(r"^(各等分|等分|为末|研末|细末|粗末|极细|各等|共为末)$")
COMPOSITION_TAIL = re.compile(r"(各等分|各等|共为末|研为末|为末|研末|细末|粗末|极细|各半|等分)$")


def parse_composition(raw: str) -> list[str]:
    """切出药名。

    括号内容**替换为分隔符**而非删除：原文靠括号分隔药名时，删除会让它们粘连
    成一段（异功散「人参（切，去顶）茯苓（去皮）白术…」原应 5 味，去括号后
    只切出 2 段），连带把药味数压到门槛以下。
    """
    text = PAREN.sub("、", raw or "")
    out: list[str] = []
    for chunk in SPLIT.split(text):
        name = DOSAGE_TAIL.sub("", chunk).strip(" 　.。")
        name = COMPOSITION_TAIL.sub("", name).strip(" 　.。")
        if not name or not (2 <= len(name) <= 8) or name in out:
            continue
        if COMPOSITION_STOP.match(name):
            continue
        out.append(name)
    return out


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_clean_pool(docs: list[dict], anchors: set[str] | None = None) -> list[int]:
    """形态清洗：只挡「明显不是可用古籍方」的条目，不再做域判定。

    与 2026-11-14 前的 build_pool 相比：
    - 删除 20 个准入词表的子串匹配（误杀 17,983 首 / 全库 86%，对控噪零贡献，
      见 eval/admission_experiment.py）
    - anchor 豁免贯穿**全部**形态清洗关卡：此前 anchors 只豁免词表与科属两关，
      12 个人工确认的同类方因剂型名 / 说明书判定 / 药味数进不了池
    - 药味门槛 3 → 2，解除《金匮》三味方等小方被误挡

    相关度判定改由 build_candidates 按证型承担（与打分同源的三选一门槛）。
    """
    anchors = anchors or set()
    out = []
    for i, d in enumerate(docs):
        f = d["function"] or ""
        if d["name"] in anchors:
            out.append(i)          # 人工确认的同类方，全部形态清洗豁免
            continue
        if (MODERN_FORM.search(d["name"]) or FOOD_FORM.search(d["name"])
                or MODERN_NAME.search(d["name"])):
            continue
        usage = d["usage"] or ""
        # 现代中成药：功效与用法均为现代规范语，且无「治/主」古籍引导词
        if (MODERN_FUNC.search(f) and MODERN_USAGE.search(usage)
                and not CLASSIC_LEAD.search(f)):
            continue
        # 明显的非脾胃科属；「脾疟/痰疟」等中焦湿热类豁免
        if OTHER_DEPT.search(f) and not OTHER_DEPT_EXEMPT.search(f):
            continue
        if len(parse_composition(d["composition_raw"])) < MIN_HERBS:
            continue
        out.append(i)
    return out


def lex_hit_scores(matched: list[list[str]], weights: dict[str, float],
                   cap: float) -> list[float]:
    """词面通道改**加权命中计数**：治法语素权重高、症候词权重低，固定上限归一。

    为什么不用 BM25 池内归一：池内归一的分值随池的大小变化（池从 1830 扩到
    14837 后 lex_max 改变，同一方的分值不可比），且实测它在 top20 的门槛普遍是
    0.00——几乎没有区分力。命中计数与池无关、可解释、可跨版本比较。

    matched 来自 bm25_scores 的第二个返回值（每篇命中的词）。
    """
    out = []
    for hits in matched:
        s = sum(weights.get(t, 1.0) for t in set(hits))
        out.append(min(1.0, s / cap) if cap else 0.0)
    return out


def build_candidates(hits, comps, guide, sim_row, comp_min, sem_gate,
                    all_lexemes=None):
    """按证型出候选集：与三路打分**同源**的三选一门槛，没有第四套词表。

    任一成立即入该证型候选：
      - 词面通道：命中该证型的映射表词（treatment ∪ manifestations ∪ L1 扩展）
      - 组成通道：与该证型指南方 / anchor 的组成 Jaccard ≥ comp_min
      - 语义通道：功效段与证型标签串的余弦 ≥ sem_gate

    返回 [(位置, 组成Jaccard)]，位置是 clean_pool 内的下标。
    """
    out = []
    lexemes = all_lexemes or set()
    for k in range(len(hits)):
        # 候选资格必须由**同源信号**给出：命中治法语素（方向证据）、
        # 组成重叠、或语义相近。纯症候词命中不再构成资格——
        # 语素化后查询词变短变常见，否则候选集会从 1.2k~2.3k 膨胀到 1.2k~3.6k，
        # 竞争加剧反而拉低召回。
        if hits[k] and any(t in lexemes for t in hits[k]):
            out.append((k, 0.0))
            continue
        c = comps[k]
        jac = 0.0
        if c:
            jac = max((len(c & g) / len(c | g) for g in guide), default=0.0)
        if jac >= comp_min:
            out.append((k, jac))
            continue
        if float(sim_row[k]) >= sem_gate:
            out.append((k, jac))
    return out


def query_terms(entry: dict, l1_atoms: list[dict], lexemes: dict
                ) -> tuple[list[str], list[str], dict[str, float]]:
    """返回 (全部查询词, 治法语素, 词权重表)。

    - 治法词改为**语素**（knowledge/treatment_lexemes.json）：古籍功效段常写
      「健脾和胃」也写「健脾」「和胃」分开，整串复合词匹配不到，方向信号会丢。
    - 治法语素是方向证据，权重高；症候词与 L1 扩展是辅证，权重低。
    - l2 扩展只取与该证型症候词**精确关联**的原子，且每个原子最多 2 个
      （否则查询词膨胀到 40+ 词，证型之间标签串趋同）。
    """
    w_dir = float(lexemes["weights"]["direction_evidence"])
    w_sym = float(lexemes["weights"]["symptom_evidence"])
    treat = list(lexemes["syndrome_lexemes"].get(entry["syndrome_id"]) or [])
    if not treat:      # 无语素表时退回复合治法词
        treat = [t.strip() for t in entry["treatment"] if len(t.strip()) >= 2]
    man = [m.strip() for m in entry["manifestations"] if len(m.strip()) >= 2]

    terms: list[str] = []
    weights: dict[str, float] = {}

    def add(term: str, w: float) -> None:
        term = term.strip()
        if len(term) < 2:
            return
        if term not in weights or w > weights[term]:
            weights[term] = w
        if term not in terms:
            terms.append(term)

    for t in treat:
        add(t, w_dir)
    for m in man:
        add(m, w_sym)
    probe_set = set(man)
    for atom in l1_atoms:
        probes = ([atom["name"]] + list(atom.get("colloquial") or [])
                  + list(atom.get("l2_expansions") or []))
        if not any(p and p in probe_set for p in probes):
            continue
        # 只取前 2 个古籍同义词，避免泛词淹没治法方向
        for a in (atom.get("l2_expansions") or [])[:2]:
            add(a, w_sym)
    return terms, treat, weights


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
    ap.add_argument("--sem-gate", type=float, default=SEM_GATE,
                    help="候选门槛：功效段与证型标签串的余弦下限")
    ap.add_argument("--comp-min", type=float, default=COMP_MIN,
                    help="候选门槛：与指南方/anchor 组成的 Jaccard 下限")
    ap.add_argument("--evidence-min", type=float, default=EVIDENCE_MIN,
                    help="证据分下限：低于此值不进候选、不建 MATCHES 边")
    ap.add_argument("--lex-cap", type=float, default=LEX_CAP,
                    help="词面命中计数的归一上限")
    ap.add_argument("--ctx-weight", type=float, default=CTX_WEIGHT,
                    help="背景分（语义+权威度）的整体权重；1.0 = 与证据分等权，"
                         "调小则证据分主导排序")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="索引输出路径（扫参时写到临时文件）")
    args = ap.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    syn_doc = load_json(SYNDROMES)
    l1_doc = load_json(L1)
    herb_doc = load_json(HERBS)
    map_doc = load_json(MAP)
    lexemes = load_json(LEXEMES)
    conflict_pairs = {frozenset(p) for p in lexemes["conflict_pairs"]}
    all_lexemes = set(lexemes["all_lexemes"])
    conflict_penalty = float(lexemes["conflict_penalty"])
    canon_map: dict[str, str] = herb_doc["name_resolution"]
    docs = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]

    all_anchors = {a for e in map_doc["syndromes"] for a in (e.get("anchors") or [])}
    clean_pool = build_clean_pool(docs, all_anchors)
    print(f"形态清洗后 {len(clean_pool)} / {len(docs)} 首"
          f"（anchors 全部豁免，{len(all_anchors & {docs[i]['name'] for i in clean_pool})}"
          f"/{len(all_anchors)} 首在内）")

    # 组成（药名归一），用于 s_comp
    def canon(names: list[str]) -> set[str]:
        return {canon_map.get(n, n) for n in names}

    comps = [canon(parse_composition(docs[i]["composition_raw"])) for i in clean_pool]
    texts = [f"{docs[i]['name']} {docs[i]['function']} {docs[i]['composition_raw']}" for i in clean_pool]
    func_texts = [docs[i]["function"] or "" for i in clean_pool]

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
    sim = q_emb @ d_emb.T          # (23, clean_pool)
    print(f"语义矩阵 {sim.shape}，完成")

    # 两跳原型：anchor 方的功效段（库中真实文本）作为同域措辞参照。
    # 单跳「证型标签串 vs 候选功效段」在措辞差异大时余弦很低；锚点是人工确认的
    # 同类方，其功效段与候选更可比。库里部分 anchor 是同名异方，用 PROTO_MIN 过滤。
    anchor_names_all = sorted({a for e in map_doc["syndromes"]
                                for a in (e.get("anchors") or []) if a in by_name})
    anchor_funcs = [by_name[a]["function"] or "" for a in anchor_names_all]
    if anchor_funcs:
        a_emb = model.encode(anchor_funcs, normalize_embeddings=True,
                             batch_size=32, show_progress_bar=False)
        proto_sim = a_emb @ d_emb.T          # (n_anchor, clean_pool)
        name_to_row = {n: i for i, n in enumerate(anchor_names_all)}
        print(f"原型锚点 {len(anchor_names_all)} 个")
    else:
        proto_sim = None
        name_to_row = {}

    index: dict = {
        "version": "1.0",
        "model": MODEL_NAME,
        "weights": {"sem": args.w_sem, "lex": args.w_lex, "comp": args.w_comp, "auth": args.w_auth},
        "top_n": args.top_n,
        "pool_size": len(clean_pool),
        "candidate_gate": {"comp_min": COMP_MIN, "sem_gate": SEM_GATE},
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
        terms, treat, lex_w = query_terms(entry, l1_doc["symptoms"], lexemes)
        # 治法词改用语素并按方向证据加权（knowledge/treatment_lexemes.json）：
        # 治法语素命中是方向证据（权重高），症候词与 L1 扩展只是辅证（权重低）。
        _, hits = bm25_scores(terms, texts)
        lex_norm = lex_hit_scores(hits, lex_w, args.lex_cap)

        sem = sim[qi]
        # 不做池内 min-max 拉伸：那会把「最不坏」的无关方强制拉到 1.0。
        # 固定区间取自实测原始余弦分布；下限放宽到 0.50，避免同名异方被硬压成 0。
        sem_lo, sem_hi = SEM_LO, SEM_HI

        # 两跳原型：取本证型 anchors 中与标签串语义相符者的功效段做原型
        proto_max = None
        if proto_sim is not None:
            rows_ = [name_to_row[a] for a in (entry.get("anchors") or [])
                     if a in name_to_row]
            rows_ = [r for r in rows_ if float(q_emb[qi] @ a_emb[r]) >= PROTO_MIN]
            if rows_:
                proto_max = proto_sim[rows_].max(axis=0)

        gcomps = guide.get(sid, [])
        # 候选门槛（与三路打分同源的三选一）：命中映射词 / 组成重叠 / 语义相近
        cand = build_candidates(hits, comps, gcomps, sem, args.comp_min,
                                args.sem_gate, all_lexemes)
        scored: list[tuple[float, int, dict, str | None]] = []
        for k, jac in cand:
            raw_sem = float(sem[k])
            if proto_max is not None:
                # 两跳原型是**融合**而非替代：用 max 会把原型的泛化一起带进来——
                # S-15 肝郁脾虚的 top1 曾是「补五脏，驻颜色」的金钗石斛丸，
                # 因其与原型（疏肝健脾一族）的余弦 0.817 高于其自身的 0.732。
                raw_sem = (SEM_PROTO_ALPHA * raw_sem
                           + (1 - SEM_PROTO_ALPHA) * float(proto_max[k]))
            s_sem = min(1.0, max(0.0, (raw_sem - sem_lo) / (sem_hi - sem_lo)))
            s_lex = lex_norm[k]
            auth = float(docs[clean_pool[k]].get("authority") or 0.6)
            # 证据分与背景分分离：门槛只看证据分，背景分只影响同证据时的次序
            evidence = args.w_lex * s_lex + args.w_comp * jac
            context = args.w_sem * s_sem + args.w_auth * auth
            if evidence < args.evidence_min:
                continue
            total = evidence + args.ctx_weight * context
            # 方向冲突：候选命中的治法语素与本证型语素方向相反，且候选未同时
            # 命中本证型语素（宽泛方同时命中两者不算冲突）。
            cand_lex = {t for t in hits[k] if t in all_lexemes}
            conflict = None
            for a in cand_lex:
                for b in treat:
                    if frozenset((a, b)) in conflict_pairs and b not in cand_lex:
                        conflict = f"{a}×{b}"
                        break
                if conflict:
                    break
            if conflict:
                total -= conflict_penalty
            parts = {"sem": s_sem, "lex": s_lex, "comp": jac, "auth": auth,
                     "evidence": round(evidence, 4)}
            scored.append((total, k, parts, conflict))

        scored.sort(key=lambda x: -x[0])
        items = []
        for total, k, parts, conflict in scored[:args.top_n]:
            d = docs[clean_pool[k]]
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
            dir_hits = [t for t in hits[k] if t in all_lexemes]
            if dir_hits:
                reasons.append("治法方向：" + "、".join(dir_hits[:4]))
            if hits[k]:
                reasons.append("命中标签：" + "、".join(hits[k][:5]))
            if not reasons:
                reasons.append("综合得分靠前（来源权威度 " + f"{parts['auth']:.2f}）")
            items.append({
                "name": d["name"],
                "composition": comp,
                "source": d.get("source", ""),
                "usage": d.get("usage", ""),
                "authority": parts["auth"],
                "function": func_texts[k],
                "scores": {sk: round(sv, 4) for sk, sv in parts.items()},
                "total": round(total, 4),
                "conflict": conflict,
                "strong": parts["evidence"] >= STRONG_MIN,
                "reasons": reasons,
            })
        # anchors 诊断：逐个看它被哪一关挡住（词面 / 组成 / 语义 / 候选门槛）
        pos_in_pool = {docs[i]["name"]: k for k, i in enumerate(clean_pool)}
        cand_keys = {k for k, _ in cand}
        diag = []
        for a in entry.get("anchors") or []:
            k = pos_in_pool.get(a)
            if k is None:
                diag.append({"name": a, "in_pool": False})
                continue
            c = comps[k]
            jac = max((len(c & g) / len(c | g) for g in gcomps), default=0.0) if c else 0.0
            diag.append({
                "name": a, "in_pool": True,
                "lex_hits": len(hits[k]), "comp": round(jac, 3),
                "sem": round(float(sem[k]), 3), "in_cand": k in cand_keys,
            })
        index["syndromes"][sid] = {
            "name": entry["name"],
            "query_terms": len(terms),
            "candidates_total": len(cand),
            "anchor_diag": diag,
            "candidates": items,
        }
        anchor_names = entry.get("anchors") or []
        got = [a for a in anchor_names if any(it["name"] == a for it in items)]
        print(f"  {sid} {entry['name'][:12]:<12} 查询词 {len(terms):3d} | 候选 {len(cand):5d} | "
              f"落盘 {len(items):3d} | anchors {len(got)}/{len(anchor_names)} | "
              f"top1: {items[0]['name'] if items else '(无候选)'}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    size = out_path.stat().st_size / 1024

    # anchors 召回率：人工确认的真同类方有多少进了落盘候选
    pairs = [(e["syndrome_id"], a) for e in map_doc["syndromes"]
             for a in (e.get("anchors") or [])]
    hit = 0
    for sid, a in pairs:
        names = [it["name"] for it in index["syndromes"][sid]["candidates"]]
        if a in names:
            hit += 1
    print(f"\nanchors 召回（落盘 top{args.top_n}）：{hit}/{len(pairs)} "
          f"({100 * hit / len(pairs):.1f}%)")
    try:
        rel = out_path.relative_to(ROOT)
    except ValueError:
        rel = out_path
    print(f"已写入 {rel}  {size:.0f} KB")
    print("版本戳:", index["source_hashes"])


if __name__ == "__main__":
    main()
