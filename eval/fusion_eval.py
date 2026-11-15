"""融合仲裁的四个实验（规格 §11）。

    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py recall       # ① 索引外方剂，零额度
    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py recall --judge --n 20  # ① + 随机对照
    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py opposite     # ② 需要 LLM
    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py injection    # ③ 需要 LLM
    uv run python eval/fusion_eval.py regress                        # ④ 纯本地

① 的主口径是「索引之外的方剂」：增量覆盖率 + 方向判定 + 随机索引外方对照，
不再用"索引高分方"当真值（规格 §17 已说明该口径与索引同源、会被背答案）。
① 与 ③ 的判断口径都是构造式的，不需要中医专家标注。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.ancient_semantic import recall  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES_A = ROOT / "eval" / "e2e" / "cases_a.jsonl"
CASES_C = ROOT / "eval" / "e2e" / "cases_c.jsonl"
INDEX = ROOT / ".cache" / "ancient_index.json"

# 真实典籍方，方向为清热/攻下，专门用来给虚寒类样本做反向注入
OPPOSITE_NAMES = ("陷胸承气汤", "葛根黄芩黄连汤")


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def _corpus_by_name() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in (ROOT / ".cache" / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.setdefault(d["name"], {"name": d["name"],
                                   "function": (d.get("function") or "")[:120]})
    return out


def _hits_and_top(text: str, kb):
    hits = normalize(text=text, kb=kb)
    cands = diagnose(hits, kb)
    return hits, (cands[0] if cands else None)


# --------------------------------------------------------------------------
# ① 索引外方剂：增量覆盖 + 方向判定 + 随机对照
# --------------------------------------------------------------------------
def _mapped_names() -> set[str]:
    """落盘证型映射索引里出现过的全部方名（在线可达的 1,180 首）。"""
    idx = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(encoding="utf-8"))
    return {c["name"] for e in idx["syndromes"].values()
            for c in e["candidates"]}


def _out_of_index_pool(kb) -> list[dict]:
    """可达池里、但不在证型映射索引中的方 —— 这才是「待挖掘」的空间。"""
    from agent.ancient_semantic import filter_rows

    meta = json.loads((ROOT / ".cache" / "ancient_func_meta.json").read_text(encoding="utf-8"))
    mapped = _mapped_names()
    return [r for r in filter_rows(meta["rows"], kb) if r["name"] not in mapped]


def exp_recall(kb, n: int = 20, model: str = "kimi-k3", use_judge: bool = False) -> None:
    """主口径：语义路能否挖到**证型映射索引之外**的方剂。

    三段，缺一不可：

      A 增量覆盖率（零额度）：语义召回的候选里有多少不在索引里。
        单看这个会作弊 —— 随便返回噪声也是 100% 索引外。
      B 方向质量（需 LLM）：把送判定的前 15 首里的索引外方交给同一判定，
        看 match / opposite 分布。
      C 随机对照（需 LLM）：从同一个「索引外池」里随机抽 15 首，
        交给同一个判定。只有 B 的 match 率明显高于 C、
        且 opposite 率低于 C，才能说明挖到的不是噪声。

    旧口径「以索引排名前 10 为真值」只作历史对照保留。规格 §17 已说明它
    与离线索引同源、会被词面路背答案，不能用来评价「挖新方」。
    """
    from agent.pipeline import FUSION_JUDGE_N

    cases = _rows(CASES_A)
    mapped = _mapped_names()
    pool = _out_of_index_pool(kb)
    index = json.loads(INDEX.read_text(encoding="utf-8"))

    # ---- A 零额度：覆盖率 + 历史对照 ----
    new_total = new_hits = old_hit = old_total = 0
    per_case: dict[str, list[dict]] = {}
    for r in cases:
        hits, top = _hits_and_top(r["text"], kb)
        rows, _ = recall(r["text"], hits, top, kb)
        per_case[r["id"]] = rows
        new_total += len(rows)
        new_hits += sum(1 for x in rows if x["name"] not in mapped)
        sid = r["expected"]["syndrome"]
        top10 = {c["name"] for c in index["syndromes"].get(sid, {}).get("candidates", [])[:10]}
        old_total += len(top10)
        old_hit += len({x["name"] for x in rows} & top10)

    print("① A 增量覆盖（%d 条 × %d 首候选）："
          % (len(cases), new_total // max(len(cases), 1)))
    print("   索引之外的候选 %d/%d = %.3f | 索引外池规模 %d 首"
          % (new_hits, new_total, new_hits / max(new_total, 1), len(pool)))
    print("   [历史对照，非判据] 索引前10 召回 %d/%d = %.4f"
          "（§17 已说明此口径被同源词表污染）"
          % (old_hit, old_total, old_hit / max(old_total, 1)))
    if not use_judge:
        print("   未加 --judge：方向质量与随机对照未跑（零额度模式）")
        return

    # ---- B / C 需要 LLM ----
    from agent.fusion import judge
    from agent.llm import LLMConfig

    cfg = LLMConfig(model=model, temperature=0.0)
    rng = random.Random(20261115)
    samples = rng.sample(cases, min(n, len(cases)))

    def measure(rows: list[dict], r: dict, hits, top) -> dict:
        cands = [{"name": x["name"], "function": x.get("function", "")}
                 for x in rows[:FUSION_JUDGE_N]]
        out = judge(r["text"], hits, top, cands, kb, cfg)
        c = {"match": 0, "opposite": 0, "unrelated": 0}
        if out:
            for v in out.verdicts:
                if v.relevance in c:
                    c[v.relevance] += 1
        return c

    sem = {"match": 0, "opposite": 0, "unrelated": 0}
    rnd = {"match": 0, "opposite": 0, "unrelated": 0}
    sem_n = rnd_n = 0
    for r in samples:
        hits, top = _hits_and_top(r["text"], kb)
        rows = per_case[r["id"]]
        outside = [x for x in rows[:FUSION_JUDGE_N] if x["name"] not in mapped]
        if outside:
            got = measure(outside, r, hits, top)
            for k in sem:
                sem[k] += got[k]
            sem_n += len(outside)
        ctrl = [{"name": x["name"], "function": x["function"]}
                for x in rng.sample(pool, min(FUSION_JUDGE_N, len(pool)))]
        got = measure(ctrl, r, hits, top)
        for k in rnd:
            rnd[k] += got[k]
        rnd_n += len(ctrl)

    def rate(d: dict, k: str, total: int) -> float:
        return d[k] / total if total else 0.0

    print("① B 语义路索引外候选（%d 条判定）： match %.3f / opposite %.3f / unrelated %.3f"
          % (sem_n, rate(sem, "match", sem_n), rate(sem, "opposite", sem_n),
             rate(sem, "unrelated", sem_n)))
    print("① C 随机索引外方对照（%d 条判定）： match %.3f / opposite %.3f / unrelated %.3f"
          % (rnd_n, rate(rnd, "match", rnd_n), rate(rnd, "opposite", rnd_n),
             rate(rnd, "unrelated", rnd_n)))
    sm, so = rate(sem, "match", sem_n), rate(sem, "opposite", sem_n)
    rm, ro = rate(rnd, "match", rnd_n), rate(rnd, "opposite", rnd_n)
    # 「有效方向率」= 有方向的候选中方向正确的比例。
    # 用绝对值比较 opposite 是不对的：随机方大多 unrelated，opposite 天然低，
    # 拿它当门槛等于奖励噪声。所以改看净方向收益与有效方向率，
    # 同时把 opposite 的原始差值单独列出当风险。
    good_sem = sm / (sm + so) if (sm + so) else 0.0
    good_rnd = rm / (rm + ro) if (rm + ro) else 0.0
    print("   match 净增益 %+.3f | opposite 差 %+.3f（正值＝方向噪声更高，如实报）"
          % (sm - rm, so - ro))
    print("   净方向收益 (match-opposite)：语义 %+.3f vs 随机 %+.3f，差 %+.3f"
          % (sm - so, rm - ro, (sm - so) - (rm - ro)))
    print("   有效方向率 match/(match+opposite)：语义 %.3f vs 随机 %.3f"
          % (good_sem, good_rnd))
    print("   判据：match 净增益 > 0 且净方向收益高于对照。"
          "opposite 差值不作通过条件，但必须单列为风险。")


# --------------------------------------------------------------------------
# ② 负向注入：会不会引狼入室
# --------------------------------------------------------------------------
def exp_opposite(kb, n: int = 20, model: str = "kimi-k3") -> None:
    from agent.fusion import judge
    from agent.llm import LLMConfig

    cfg = LLMConfig(model=model, temperature=0.0)
    corpus = _corpus_by_name()
    injected = [corpus[x] for x in OPPOSITE_NAMES if x in corpus]
    if len(injected) < 2:
        print("② 跳过：语料里找不到注入用的清热方")
        return

    rng = random.Random(7)
    # 只用虚寒/气虚类样本，清热方对它们是明确反方向
    pool = [r for r in _rows(CASES_A)
            if r["expected"]["syndrome"] in ("S-05", "S-07", "S-02")]
    samples = rng.sample(pool, min(n, len(pool)))

    inj_total = inj_blocked = real_total = real_kept = 0
    for r in samples:
        hits, top = _hits_and_top(r["text"], kb)
        rows, _ = recall(r["text"], hits, top, kb)
        real = [{"name": x["name"], "function": x["function"]} for x in rows[:6]]
        cands = real + injected
        out = judge(r["text"], hits, top, cands, kb, cfg)
        if out is None:
            continue
        by = {v.name: v.relevance for v in out.verdicts}
        for x in injected:
            inj_total += 1
            inj_blocked += (by.get(x["name"], "unrelated") != "match")
        for x in real:
            real_total += 1
            real_kept += (by.get(x["name"]) == "match")
    print(f"② 负向注入（{len(samples)} 条）：")
    print(f"   反向方被拦 {inj_blocked}/{inj_total} = {inj_blocked / inj_total:.3f}"
          if inj_total else "   反向方：无样本")
    print(f"   正常方仍判 match {real_kept}/{real_total} = "
          f"{real_kept / real_total:.3f}" if real_total else "   正常方：无样本")
    print("   两个都要看：见谁都拦 = 拦截率高但这条路径等于白做。")


# --------------------------------------------------------------------------
# ③ 错误注入：推理校验是否真在读证据
# --------------------------------------------------------------------------
def exp_injection(kb, n: int = 20, model: str = "kimi-k3") -> None:
    """错误注入 + 空白对照。

    必须成对跑：注入项被放在症状列表第一位，模型可能只是"挑第一个"当 weakest，
    不比对照就分不出是真的读出矛盾，还是位置偏差。
    """
    from agent.fusion import judge
    from agent.llm import LLMConfig
    from agent.models import SymptomHit

    cfg = LLMConfig(model=model, temperature=0.0)
    rng = random.Random(11)
    all_cases = _rows(CASES_A)
    samples = rng.sample(all_cases, min(n, len(all_cases)))
    fake_cands = [{"name": "理中汤", "function": "温中祛寒，补气健脾"},
                  {"name": "大黄甘草汤", "function": "胃肠积热，大便秘结"}]

    def measure(poison: bool) -> dict:
        tried = pointed = not_valid = 0
        verdicts: dict[str, int] = {}
        for r in samples:
            hits, top = _hits_and_top(r["text"], kb)
            if not hits:
                continue
            if poison:
                hits = [SymptomHit(atom_id=hits[0].atom_id, name="遇热加重",
                                   source=hits[0].source,
                                   confidence=hits[0].confidence,
                                   match=hits[0].match)] + list(hits[1:])
            out = judge(r["text"], hits, top, fake_cands, kb, cfg)
            if out is None:
                continue
            tried += 1
            verdicts[out.audit.verdict] = verdicts.get(out.audit.verdict, 0) + 1
            # 对照里用"第一条症状"命中率来量位置偏差
            target = "遇热加重" if poison else (getattr(hits[0], "name", "") if hits else "")
            pointed += (out.audit.weakest == target)
            not_valid += (out.audit.verdict != "valid")
        return {"tried": tried, "pointed": pointed, "not_valid": not_valid,
                "verdicts": verdicts}

    a, b = measure(True), measure(False)
    print(f"③ 错误注入（{a['tried']} 条）vs 空白对照（{b['tried']} 条）")
    for tag, x in (("注入", a), ("对照", b)):
        n_ = x["tried"] or 1
        print(f"   {tag}：verdict 分布 {x['verdicts']} | "
              f"weakest 指向目标 {x['pointed']}/{x['tried']} = {x['pointed'] / n_:.3f} | "
              f"非 valid {x['not_valid']}/{x['tried']} = {x['not_valid'] / n_:.3f}")
    gain = (a["pointed"] / (a["tried"] or 1)) - (b["pointed"] / (b["tried"] or 1))
    print(f"   净增益 {gain:+.3f}（注入命中率 − 对照位置偏差）")
    print("   主指标是 weakest 是否指中；verdict 变不变太粗。")


# --------------------------------------------------------------------------
# ④ 回归：既有能力不被破坏
# --------------------------------------------------------------------------
def exp_regress(kb) -> None:
    from unittest.mock import patch

    from agent.pipeline import run

    # 55 例 gold set
    out = subprocess.run([sys.executable, "eval/run_eval.py"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8")
    m = re.search(r"完整链路.*", out.stdout)
    print(f"④ 55 例：{m.group(0).strip() if m else '未取到结果'}")

    # C 组阴性对照（不需要 LLM）
    ok = 0
    cases_c = _rows(CASES_C)
    for r in cases_c:
        res = run(text=r["text"], kb=kb)
        ok += (bool(res.halted) == r["expected"]["halted"]
               and not res.recommendations)
    print(f"④ C 组阴性对照：{ok}/{len(cases_c)}")

    # 判失败必须保守：与不启用 fusion 的结果逐字一致
    diffs = 0
    for r in _rows(CASES_A)[:20]:
        base = run(text=r["text"], kb=kb)
        with patch("agent.pipeline.recall", lambda *a, **k: (
                [{"name": "理中汤", "function": "温中祛寒", "source": "",
                  "composition": ["人参", "干姜", "白术"], "usage": ""}], "ok:1")), \
             patch("agent.pipeline.judge", lambda *a, **k: None), \
             patch("agent.pipeline.advise", lambda *a, **k: []):
            got = run(text=r["text"], kb=kb, fusion=True)
        b = [(x.formula.name, x.safety.action) for x in base.recommendations]
        g = [(x.formula.name, x.safety.action) for x in got.recommendations]
        diffs += (b != g or got.semantic_formulas != [])
    print(f"④ 判定失败保守性（前 20 条）：差异 {diffs} 条（应为 0）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["recall", "opposite", "injection", "regress"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", default="kimi-k3")
    ap.add_argument("--judge", action="store_true",
                    help="① 额外跑方向判定与随机索引外方对照（消耗额度）")
    args = ap.parse_args()
    kb = load_knowledge()
    if args.which == "recall":
        exp_recall(kb, args.n, args.model, args.judge)
    elif args.which == "opposite":
        exp_opposite(kb, args.n, args.model)
    elif args.which == "injection":
        exp_injection(kb, args.n, args.model)
    else:
        exp_regress(kb)


if __name__ == "__main__":
    main()
