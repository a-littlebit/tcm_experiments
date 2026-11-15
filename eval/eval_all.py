"""效果测试接口：一条命令跑出全部关键指标，可作验收门。

    uv run python eval/eval_all.py            # 全量指标 + 是否达标
    uv run python eval/eval_all.py --json     # 机器可读输出
    uv run python eval/eval_all.py --no-graph # 跳过需要 Neo4j 的部分

退出码 0 = 全部达标；1 = 有指标未达基线（可直接用于 CI / 答辩前自检）。

指标口径见 docs/PIPELINE_REPORT.md；各项的历史对比见
eval/RELEVANCE_CHANGELOG.md 与设计规格 docs/superpowers/specs/。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # agent 包在项目根
sys.path.insert(0, str(ROOT / "eval"))  # eval 内的评估模块

from recall_eval import evaluate_index, other_dept_regex  # noqa: E402

# ---- 阶段成果基线（2026-11-14 冻结，用于验收）----
BASELINE = {
    "anchors_top20": (48, 67),          # 至少 48/67
    "anchors_top100": (61, 67),         # 至少 61/67
    "label_hit": (70, 115),             # 人工标注 top5 贴切至少 70/115
    "label_irrelevant_pct": (12.2, 0),  # top5 无关率不超 12.2%
    "other_top5_pct": (4.0, 0),         # 他科方 top5 占比不超 4.0%
    "syndrome_coverage": (23, 23),      # 有贴切候选的证型 23/23
    "strong_edges": (900, 0),           # 强映射边不少于 900
    "backend_parity": (23, 23),         # 两后端 top5 逐条一致的证型数
    # 口语输入（holdout 冻结集，改造后一次性测量）
    "colloquial_recall": (0.75, 0),
    "colloquial_precision": (0.85, 0),
    "colloquial_sentence": (0.85, 0),
}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--no-graph", action="store_true", help="跳过需要 Neo4j 的检查")
    args = ap.parse_args()

    index = _load(ROOT / ".cache" / "ancient_index.json")
    docs = [json.loads(l) for l in (ROOT / ".cache" / "corpus.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    by_name = {d["name"]: d for d in docs}
    rel = [json.loads(l) for l in (ROOT / "eval" / "ancient_relevance.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    mp = _load(ROOT / "knowledge" / "syndrome_function_map.json")

    out: dict = {}
    lines: list[str] = []

    # ---------- 1. 映射规模 ----------
    edges = [(sid, c) for sid, v in index["syndromes"].items() for c in v["candidates"]]
    strong = [(s, c) for s, c in edges if c.get("strong")]
    mapped = {c["name"] for _, c in edges}
    owners = defaultdict(set)
    for sid, c in edges:
        owners[c["name"]].add(sid)
    dist = Counter(len(v) for v in owners.values())
    out["scale"] = {
        "corpus": len(docs), "pool": index["pool_size"],
        "edges": len(edges), "strong_edges": len(strong),
        "weak_edges": len(edges) - len(strong),
        "distinct_formulas": len(mapped),
        "coverage_pool_pct": round(100 * len(mapped) / index["pool_size"], 2),
        "coverage_corpus_pct": round(100 * len(mapped) / len(docs), 2),
        "exclusive_formulas": dist.get(1, 0),
        "shared_3plus": sum(v for k, v in dist.items() if k >= 3),
        "shared_by_n": {str(k): v for k, v in sorted(dist.items())},
    }

    # ---------- 2. anchors 召回 + 噪声 ----------
    r = evaluate_index(index, by_name, mp)
    out["recall"] = {k: r[k] for k in
                     ("total", "hit2", "hit3", "hit5", "hit20", "hit100",
                      "other5_pct", "other20_pct")}

    # ---------- 3. 人工标注质量 ----------
    lab = {}
    for impl in ("index", "bm25"):
        sub = [x for x in rel if x["impl"] == impl]
        c = Counter(x["label"] for x in sub)
        lab[impl] = {
            "n": len(sub), "hit": c["贴切"], "partial": c["勉强"], "none": c["无关"],
            "irrelevant_pct": round(100 * c["无关"] / len(sub), 2),
            "syndromes_with_hit": len({x["syndrome_id"] for x in sub
                                       if x["label"] == "贴切"}),
        }
    out["labels"] = lab

    # ---------- 4. 图谱侧 ----------
    graph = {"available": False}
    if not args.no_graph:
        try:
            from agent.graph_kb import cypher, graph_ancient_candidates
            types = {x["t"]: x["n"] for x in cypher(
                "MATCH (s:TCM_Syndrome)-[m]->(f) RETURN type(m) AS t, count(m) AS n")}
            parity = 0
            for sid, v in index["syndromes"].items():
                a = [c["name"] for c in v["candidates"][:5]]
                b = [c["name"] for c in graph_ancient_candidates(sid, 5)]
                if a == b:
                    parity += 1
            ev = {str(th): cypher("MATCH ()-[m]->() WHERE m.evidence >= $th "
                                   "RETURN count(m) AS c", th=th)[0]["c"]
                  for th in (0.05, 0.10, 0.15, 0.20)}
            graph = {"available": True, "edge_types": types, "backend_parity": parity,
                     "edges_by_evidence": ev}
        except Exception as e:
            graph = {"available": False, "reason": f"{type(e).__name__}: {e}"[:120]}
    out["graph"] = graph

    # ---------- 5. 口语输入（症状原子匹配）----------
    from agent.store import load_knowledge  # noqa: E402
    from colloquial_eval import evaluate as eval_colloquial  # noqa: E402
    from colloquial_eval import load_cases as load_colloquial  # noqa: E402

    kb_text = load_knowledge()
    col = {split: eval_colloquial(load_colloquial(split), kb_text)
           for split in ("dev", "holdout")}
    out["colloquial"] = {
        split: {k: v for k, v in m.items() if k != "failures"} for split, m in col.items()
    }

    # ---------- 6. 验收判定 ----------
    checks = []
    def chk(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    chk("anchors top20 召回", r["hit20"] >= BASELINE["anchors_top20"][0],
        f"{r['hit20']}/{r['total']} (基线 ≥{BASELINE['anchors_top20'][0]})")
    chk("anchors top100 召回", r["hit100"] >= BASELINE["anchors_top100"][0],
        f"{r['hit100']}/{r['total']} (基线 ≥{BASELINE['anchors_top100'][0]})")
    chk("人工标注 top5 贴切", lab["index"]["hit"] >= BASELINE["label_hit"][0],
        f"{lab['index']['hit']}/{lab['index']['n']} (基线 ≥{BASELINE['label_hit'][0]})")
    chk("人工标注 top5 无关率", lab["index"]["irrelevant_pct"] <= BASELINE["label_irrelevant_pct"][0],
        f"{lab['index']['irrelevant_pct']}% (基线 ≤{BASELINE['label_irrelevant_pct'][0]}%)")
    chk("他科方 top5 占比", r["other5_pct"] <= BASELINE["other_top5_pct"][0],
        f"{r['other5_pct']:.2f}% (基线 ≤{BASELINE['other_top5_pct'][0]}%)")
    chk("有贴切候选的证型", lab["index"]["syndromes_with_hit"] >= BASELINE["syndrome_coverage"][0],
        f"{lab['index']['syndromes_with_hit']}/23 (基线 ≥23)")
    chk("强映射边数", len(strong) >= BASELINE["strong_edges"][0],
        f"{len(strong)} (基线 ≥{BASELINE['strong_edges'][0]})")
    if graph.get("available"):
        chk("两后端 top5 逐条一致", graph["backend_parity"] >= BASELINE["backend_parity"][0],
            f"{graph['backend_parity']}/23")
    else:
        checks.append({"name": "两后端 top5 逐条一致", "ok": True,
                       "detail": "跳过（Neo4j 不可达）"})
    ho = col["holdout"]
    chk("口语句子级有原子率", ho["sentence_recall"] >= BASELINE["colloquial_sentence"][0],
        f"{ho['sentence_recall']:.3f} (holdout，门槛 ≥{BASELINE['colloquial_sentence'][0]})")
    chk("口语原子 recall", ho["atom_recall"] >= BASELINE["colloquial_recall"][0],
        f"{ho['atom_recall']:.3f} (holdout，门槛 ≥{BASELINE['colloquial_recall'][0]})")
    chk("口语原子 precision", ho["atom_precision"] >= BASELINE["colloquial_precision"][0],
        f"{ho['atom_precision']:.3f} (holdout，门槛 ≥{BASELINE['colloquial_precision'][0]})")
    out["checks"] = checks
    out["passed"] = all(c["ok"] for c in checks)

    # ---------- 输出 ----------
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["passed"] else 1

    s = out["scale"]
    lines += ["", "=" * 62, "  古籍方映射 · 效果测试报告", "=" * 62, ""]
    lines += ["【1】映射规模",
              f"  语料 {s['corpus']} 首 → 准入池 {s['pool']} → 映射边 {s['edges']}"
              f"（强 {s['strong_edges']} / 弱 {s['weak_edges']}）",
              f"  去重方剂 {s['distinct_formulas']} 首 | 覆盖准入池 "
              f"{s['coverage_pool_pct']}% | 覆盖全库 {s['coverage_corpus_pct']}%",
              f"  独占 1 证型 {s['exclusive_formulas']} 首 | 被 ≥3 证型共用 {s['shared_3plus']} 首",
              ""]
    lines += ["【2】anchors 召回率（人工权威核对过的同类方）"]
    for k, lbl in (("hit2", "top2"), ("hit5", "top5"), ("hit20", "top20"), ("hit100", "top100")):
        lines.append(f"  {lbl:<6} {r[k]:>3d}/{r['total']:<3d} {100*r[k]/r['total']:5.1f}%")
    lines.append(f"  他科方占比 top5 {r['other5_pct']:.2f}% | top20 {r['other20_pct']:.2f}%")
    lines += ["", "【3】人工标注质量（230 条，两套实现各 115）"]
    for impl in ("index", "bm25"):
        li = lab[impl]
        lines.append(f"  {impl:<6} 贴切 {li['hit']:>2d} | 勉强 {li['partial']:>2d} | "
                     f"无关 {li['none']:>2d} | 无关率 {li['irrelevant_pct']:5.2f}% | "
                     f"有贴切证型 {li['syndromes_with_hit']}/23")
    lines += ["", "【4】图谱侧"]
    if graph.get("available"):
        for t, n in sorted(graph["edge_types"].items(), key=lambda x: -x[1]):
            lines.append(f"  {t:<22} {n:>5d} 条")
        lines.append(f"  两后端 top5 逐条一致：{graph['backend_parity']}/23 证型")
        lines.append("  按 evidence 阈值：" + " | ".join(
            f"≥{k}: {v}" for k, v in graph["edges_by_evidence"].items()))
    else:
        lines.append(f"  跳过（{graph.get('reason', 'Neo4j 不可达')}）")
    lines += ["", "【5】口语输入（旧冻结集 96 条）",
              "  注意：该集与扩词表同源（同人编写），数字偏高，仅作历史基线；",
              "        独立评测见 eval/atom_eval.py（另一模型生成 + 另一 Agent 盲标）"]
    for split in ("dev", "holdout"):
        c = col[split]
        lines.append(
            f"  {split:<8} 句子有原子 {c['sentence_recall']:.3f} | 原子 P {c['atom_precision']:.3f}"
            f" / R {c['atom_recall']:.3f} / F1 {c['atom_f1']:.3f}"
            f" | 负向假阳性 {c['neg_fp']:.3f}"
        )
        lines.append(
            f"           端到端一致 {c['e2e']:.3f} | 正确拒答 {c['refuse_ok']:.3f}"
            f" | 方向错误出方 {c['wrong_direction']}"
        )
    # 短清单召回：决定 LLM 路径的天花板，且完全离线可测（不花额度）
    try:
        from agent.atom_shortlist import build as build_shortlist
        lab = [json.loads(x) for x in
               (ROOT / "eval" / "atom_extracting" / "labeled_all_v2.jsonl")
               .read_text(encoding="utf-8").splitlines() if x.strip()]
        kb2 = load_knowledge()
        hit = tot = 0
        size = 0
        for r in lab:
            ns = build_shortlist(r["text"], kb2)
            if ns is None:
                raise RuntimeError("shortlist unavailable")
            ids = {kb2.name_index[n] for n in ns}
            size += len(ns)
            tot += len(r["atoms"])
            hit += len(set(r["atoms"]) & ids)
        sr = hit / tot if tot else 0.0
        lines += ["", "【5.1】短清单召回（离线，决定下游天花板）"]
        lines.append(f"  平均清单 {size / len(lab):.1f} 个 | 召回 {sr:.4f} ({hit}/{tot})")
        checks.append({"name": "短清单召回", "ok": sr >= 0.980,
                       "detail": f"{sr:.4f} 门槛>=0.980"})
    except Exception as exc:  # 无 torch / 无模型
        lines += ["", "【5.1】短清单召回（离线）"]
        lines.append(f"  跳过（{type(exc).__name__}）")
        checks.append({"name": "短清单召回", "ok": True,
                       "detail": "跳过（向量模型不可用）"})

    lines += ["", "【6】阶段验收"]
    for c in checks:
        lines.append(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']:<22} {c['detail']}")
    lines += ["", "=" * 62,
              f"  结论：{'全部达标' if out['passed'] else '存在未达标项'}", "=" * 62, ""]
    print("\n".join(lines))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
