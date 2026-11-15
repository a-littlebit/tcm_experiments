"""融合仲裁的四个实验（规格 §11）。

    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py recall       # ① 零额度，先跑这个
    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py opposite     # ② 需要 LLM
    HF_HUB_OFFLINE=1 <py310-python> eval/fusion_eval.py injection    # ③ 需要 LLM
    uv run python eval/fusion_eval.py regress                        # ④ 纯本地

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
# ① 留一边：语义路径能否找回"从证型映射里扣掉"的方
# --------------------------------------------------------------------------
def exp_recall(kb, n_per_syndrome: int = 10) -> None:
    """只测检索层，零 LLM 成本。

    两个口径分开报，因为"隐藏哪些方"会决定结论：

    A（主口径）隐藏**索引排名前 N**：这些是映射路径认为最贴切的方，
      也是新路径真正该能找回的。分母再扣掉被形态/毒性过滤挡掉的（不可达）。
    B（对照口径）从全部 100 个候选里随机抽 N：其中大多是低分噪声，
      本来就不该被描述召回，只作为"别把噪声当 KPI"的提醒。

    随机基线 = N × top30 / 可达池大小，与口径 A 比较倍数。
    """
    from agent.ancient_semantic import filter_rows

    index = json.loads(INDEX.read_text(encoding="utf-8"))
    meta = json.loads((ROOT / ".cache" / "ancient_func_meta.json").read_text(encoding="utf-8"))
    kept = {r["name"] for r in filter_rows(meta["rows"], kb)}
    pool = len(kept)
    rng = random.Random(20261115)

    top_hidden: dict[str, set[str]] = {}
    rand_hidden: dict[str, set[str]] = {}
    for sid, entry in index["syndromes"].items():
        names = [c["name"] for c in entry["candidates"]]
        top_hidden[sid] = {n for n in names[:n_per_syndrome] if n in kept}
        rand_hidden[sid] = {n for n in rng.sample(names, min(n_per_syndrome, len(names)))
                            if n in kept}

    cases = _rows(CASES_A)
    found: dict[str, set[str]] = {}
    for r in cases:
        hits, top = _hits_and_top(r["text"], kb)
        rows, _ = recall(r["text"], hits, top, kb)
        found[r["id"]] = {x["name"] for x in rows}

    def score(hidden: dict[str, set[str]]):
        hit = tot = 0
        for r in cases:
            sid = r["expected"]["syndrome"]
            want = hidden.get(sid) or set()
            hit += len(found.get(r["id"], set()) & want)
            tot += len(want)
        return hit, tot

    for tag, hidden in (("A 前 N 名（主口径）", top_hidden),
                        ("B 随机抽（对照）", rand_hidden)):
        hit, tot = score(hidden)
        rate = hit / tot if tot else 0.0
        baseline = n_per_syndrome * 30 / pool
        print(f"① {tag}：{hit}/{tot} = {rate:.4f}"
              f" | 随机基线 {baseline:.4f} | {rate / baseline:.1f}×")
    print(f"   可达池 {pool} 首；判据：≥0.10 且 >5× 随机即检索层成立。")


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
    args = ap.parse_args()
    kb = load_knowledge()
    if args.which == "recall":
        exp_recall(kb)
    elif args.which == "opposite":
        exp_opposite(kb, args.n, args.model)
    elif args.which == "injection":
        exp_injection(kb, args.n, args.model)
    else:
        exp_regress(kb)


if __name__ == "__main__":
    main()
