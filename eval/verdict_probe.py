"""verdict 判别力探针：三种 prompt 形态 × 干净/注入样本。

动机（规格 §19）：真实 prompt 里把主次症判据的所有 ✓ 改成 ✗，
模型仍判 valid、还写"证据链完整" —— 判据表没被读，模型只是顺着
「已识别症状 + 当前证型」复述结论。

本实验检验：把"识别结果"从**事实**降级为**待审计材料**，能否让 verdict
重新具备判别力。

    P0 原样
    P1 去勾叉 ✓✗ + 去来源标签 (llm)/(exact) + 加「待审计」说明
    P2 = P1 再删掉「已识别症状」整行（完全不给识别结果）

    C  干净（无注入）
    I1 证型注入：把「当前证型 / 主症 / 次症 / 治法」**整块**换成方向相反的
       证型，**患者原话与舌脉不变**（规格 §25.3：只换证型名和治法会留下
       "证型说 A、条目是 B"的内部矛盾，注入太显眼）
    I2 症状注入：把「已识别症状」第一项换成相反症状「遇热加重」，原话不变

必须同时看 C 与 I1：只看注入组会把"见谁都拦"误当成有效。
统计按「系统 Top-1 是否等于 expected」分两层 —— 干净组的 non-valid
混了"正确发现系统错误"与"模型误判"，不分层会把模型的对记成错（规格 §26）。

口径（规格 §22）：`--atoms lex` 用纯词法 hits（§20/§21 的历史数字）；
`--atoms llm` 用生产路径 `run(llm_atoms=True)` 的 hits/top（粗筛 + LLM 精排）。
两者原子集合 Jaccard 仅 0.443，历史结论不能跨口径直接引用。

    HF_HUB_OFFLINE=1 <py310-python> eval/verdict_probe.py --n 20 \\
        --atoms llm --workers 4 --skip-p2 --model qwen3.8-omni-flash

`--workers > 1` 并发时本地 usage.json 计数可能偏低（读-改-写竞争），
不影响实验结果。结果只是诊断，不改生产 prompt。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.fusion import (AUDIT_NOTICE, _JUDGE_SYSTEM, _judge_prompt,  # noqa: E402
                         _strip_fence, chat)
from agent.ancient_semantic import recall  # noqa: E402
from agent.diagnose import diagnose  # noqa: E402
from agent.llm import LLMConfig, usage_summary  # noqa: E402
from agent.normalize import normalize  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

CASES_A = ROOT / "eval" / "e2e" / "cases_a.jsonl"

# 与生产共用同一段文本，不在两处各写一份
AUDIT = AUDIT_NOTICE

COLD_ID = "S-04"   # 脾胃湿热证
HOT_ID = "S-05"    # 脾胃虚寒（弱）证


def _syn(kb, sid: str) -> dict:
    return next(s for s in kb.syndromes["syndromes"] if s["id"] == sid)


def replace_syndrome_block(user: str, syn: dict) -> str:
    """把证型块（证型名 / 主症 / 次症 / 治法）整块换成目标证型的。

    只换这四行，**保留「舌脉」行** —— 那是患者客观检查结果，不该随
    系统判错而改变。这样注入才像"系统把证型和判据都判错了"，
    而不是"证型说 A、条目是 B"的内部矛盾（规格 §25.3）。
    """
    out: list[str] = []
    in_block = False
    for line in user.split("\n"):
        s = line.strip()
        if s.startswith("当前证型："):
            out.append(f"当前证型：{syn['name']}（confirmed）")
            in_block = True
            continue
        if in_block and s.startswith("主症："):
            items = [it.get("text", "") for it in (syn.get("primary") or [])]
            if items:
                out.append("  主症：" + " ".join(items))
            continue
        if in_block and s.startswith("次症："):
            items = [it.get("text", "") for it in (syn.get("secondary") or [])]
            if items:
                out.append("  次症：" + " ".join(items))
            continue
        if in_block and s.startswith("治法："):
            out.append(f"治法：{syn['treatment_principle']}")
            in_block = False
            continue
        out.append(line)
    return "\n".join(out)


def _sat(evidence, item: dict) -> bool:
    for ev in evidence:
        if (ev.text or "").strip() == (item.get("text") or "").strip():
            return bool(ev.satisfied)
    return False


def build_legacy(text: str, hits, top, cands: list[dict], kb) -> str:
    """P0 历史形态（带 ✓✗ 与来源标签、无审计说明），只作对照用。

    这是规格 §20 落地前的原 prompt，保留在 eval 侧以便复现实验；
    生产代码已改成 P1，不要把它搬回去。
    """
    names = "、".join(
        f"{getattr(h, 'name', h)}（{getattr(h, 'match', 'exact')}）" for h in hits
    ) or "（无）"
    syn = next((s for s in kb.syndromes["syndromes"]
                if s["id"] == getattr(top, "syndrome_id", "")), None)
    lines = [f"患者原话：{text}",
             f"已识别症状：{names}",
             f"当前证型：{getattr(top, 'name', '')}（{getattr(top, 'tier', '')}）"]
    if syn:
        for kind, label in (("primary", "主症"), ("secondary", "次症")):
            items = syn.get(kind) or []
            if not items:
                continue
            marks = []
            for item in items:
                mark = "✓" if _sat(getattr(top, "evidence", []), item) else "✗"
                marks.append(f"{mark}{item.get('text', '')}")
            lines.append(f"  {label}：" + " ".join(marks))
        tongue = (syn.get("tongue") or {}).get("raw", "")
        pulse = (syn.get("pulse") or {}).get("raw", "")
        if tongue or pulse:
            lines.append(f"  舌脉：{tongue} {pulse}"
                         f"（符合度 {getattr(top, 't_ratio', 0.0):.2f}）")
        lines.append(f"治法：{syn['treatment_principle']}")
    lines.append("")
    lines.append(f"候选方（{len(cands)} 首）：")
    for i, c in enumerate(cands, 1):
        lines.append(f"[{i}] {c['name']} | {c.get('function', '')}")
    return "\n".join(lines)


def build_base(text: str, hits, top, kb):
    rows, _ = recall(text, hits, top, kb)
    cands = [{"name": x["name"], "function": x.get("function", "")} for x in rows[:15]]
    return build_legacy(text, hits, top, cands, kb), cands


def strip_marks(user: str) -> str:
    """P1：去来源标签、去勾叉、加待审计说明。"""
    out = []
    for line in user.split("\n"):
        if line.startswith("已识别症状："):
            line = re.sub(r"（(?:llm|exact|defiller|pattern|fuzzy|click|modality)）",
                          "", line)
        if line.strip().startswith(("主症：", "次症：")):
            line = line.replace("✓", "").replace("✗", "")
        out.append(line)
    return AUDIT + "\n".join(out)


def drop_hits(user: str) -> str:
    """P2：在 P1 基础上删掉「已识别症状」整行。"""
    return "\n".join(l for l in user.split("\n")
                     if not l.startswith("已识别症状："))


def inject_syndrome(user: str, kb) -> str:
    """I1：把证型块整块换成方向相反的一组，患者原话与舌脉不变。"""
    is_hot = any(w in user for w in ("温中", "散寒", "温胃", "回阳"))
    target = _syn(kb, COLD_ID if is_hot else HOT_ID)
    return replace_syndrome_block(user, target)


def inject_symptom(user: str) -> str:
    """I2：把症状行第一项替换为相反症状，原话不变。"""
    out = []
    for line in user.split("\n"):
        if line.startswith("已识别症状："):
            parts = [p.strip() for p in line.split("：", 1)[1].split("、")]
            parts[0] = re.sub(r"^[^（]+", "遇热加重", parts[0])
            line = "已识别症状：" + "、".join(parts)
        out.append(line)
    return "\n".join(out)


def call(user: str, cfg) -> dict:
    raw = chat([{"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user}], cfg)
    try:
        return json.loads(_strip_fence(raw)).get("reasoning") or {}
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--atoms", choices=["lex", "llm"], default="lex",
                    help="hits 口径：lex=纯词法（历史），llm=生产粗筛+LLM精排")
    ap.add_argument("--workers", type=int, default=1,
                    help="并发调用数；>1 时本地 usage.json 计数可能偏低，不影响结果")
    ap.add_argument("--skip-p2", action="store_true", help="只跑 P0/P1")
    ap.add_argument("--variants", default="P0,P1",
                    help="只跑指定形态，逗号分隔（如 P1 只跑待审计形态，省额度）")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor

    from agent.pipeline import run

    kb = load_knowledge()
    cfg = LLMConfig(model=args.model, temperature=0.0)
    rows = [json.loads(x) for x in CASES_A.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    rng = random.Random(11)   # 与实验 ③ 同 seed，便于对照
    samples = rng.sample(rows, min(args.n, len(rows)))

    before = usage_summary()["total_tokens"]
    jobs: list[tuple[str, str, str]] = []
    for r in samples:
        if args.atoms == "llm":
            res = run(text=r["text"], kb=kb, llm_atoms=True, llm_cfg=cfg)
            hits, top = res.hits, res.top
        else:
            hits = normalize(text=r["text"], kb=kb)
            cs = diagnose(hits, kb)
            top = cs[0] if cs else None
        if top is None:
            continue
        base, cands = build_base(r["text"], hits, top, kb)
        p1 = strip_marks(base)
        # 同源校验：实验里的 P1 必须与生产 _judge_prompt 逐字一致
        assert p1 == _judge_prompt(r["text"], hits, top, cands, kb),             "P1 与生产 prompt 不一致，请同步 agent/fusion.py 与 eval/verdict_probe.py"
        ok = top.syndrome_id == r["expected"]["syndrome"]
        want = {v.strip().upper() for v in args.variants.split(",") if v.strip()}
        prompts: dict[str, dict] = {}
        if "P0" in want:
            prompts["P0"] = {"C": base, "I1": inject_syndrome(base, kb),
                             "I2": inject_symptom(base)}
        if "P1" in want:
            prompts["P1"] = {"C": p1, "I1": inject_syndrome(p1, kb),
                             "I2": inject_symptom(p1)}
        if "P2" in want and not args.skip_p2:
            p2 = drop_hits(p1)
            prompts["P2"] = {"C": p2, "I1": inject_syndrome(p2, kb)}
        for tag, conds in prompts.items():
            for cond, user in conds.items():
                jobs.append((tag, cond, user, ok))

    def work(job):
        tag, cond, user, ok = job
        return tag, cond, ok, call(user, cfg)

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(work, jobs))
    else:
        results = [work(j) for j in jobs]

    stat: dict[tuple[str, str, bool], dict] = {}
    for tag, cond, ok, d in results:
        s = stat.setdefault((tag, cond, ok),
                            {"valid": 0, "weak": 0, "invalid": 0,
                             "weakest_hit": 0, "weakest_empty": 0,
                             "n": 0, "parse_fail": 0})
        s["n"] += 1
        v = d.get("verdict", "")
        if v in ("valid", "weak", "invalid"):
            s[v] += 1
        else:
            s["parse_fail"] += 1
        w = (d.get("weakest") or "").strip()
        s["weakest_empty"] += (not w)
        s["weakest_hit"] += (w == "遇热加重")

    print("样本 %d 条 | 模型 %s | atoms=%s | workers=%d | 新增 token %d"
          % (len(samples), args.model, args.atoms, args.workers,
             usage_summary()["total_tokens"] - before))
    for ok, label in ((True, "系统判对 —— 这里的 non-valid 才是真误杀"),
                      (False, "系统判错 —— 这里的 non-valid 是正确拦截")):
        if not any(k[2] == ok for k in stat):
            continue
        print()
        print("【%s】" % label)
        print("%-4s %-4s %7s %7s %8s %10s %10s %10s"
              % ("变体", "条件", "valid", "weak", "invalid", "non-valid",
                 "weakest命中", "weakest空"))
        for tag in ("P0", "P1", "P2"):
            for cond in ("C", "I1", "I2"):
                s = stat.get((tag, cond, ok))
                if not s:
                    continue
                n = s["n"] or 1
                print("%-4s %-4s %7.3f %7.3f %8.3f %10.3f %10.3f %10.3f"
                      % (tag, cond, s["valid"] / n, s["weak"] / n,
                         s["invalid"] / n, (s["weak"] + s["invalid"]) / n,
                         s["weakest_hit"] / n, s["weakest_empty"] / n)
                      + ("  解析失败 %d" % s["parse_fail"] if s["parse_fail"] else ""))
    print()
    for tag in ("P0", "P1", "P2"):
        for ok, label in ((True, "判对子集真误杀"), (False, "判错子集拦截")):
            c, i = stat.get((tag, "C", ok)), stat.get((tag, "I1", ok))
            if not c or not i:
                continue
            cn, inn = c["n"] or 1, i["n"] or 1
            non_c = (c["weak"] + c["invalid"]) / cn
            non_i = (i["weak"] + i["invalid"]) / inn
            inv_c = c["invalid"] / cn
            inv_i = i["invalid"] / inn
            print("%s [%s]：non-valid %.3f → %.3f（净 %+.3f）| "
                  "invalid %.3f → %.3f（净 %+.3f）"
                  % (tag, label, non_c, non_i, non_i - non_c, inv_c, inv_i,
                     inv_i - inv_c))
    print()
    print("判据：误杀只看「系统判对」子集；「系统判错」子集上的 non-valid "
          "是模型正确发现系统错误，不能算误杀。")


if __name__ == "__main__":
    main()
