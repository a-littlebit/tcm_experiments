"""古籍方静态索引的在线接入测试。

覆盖：索引可用 / 缺失 / 版本戳失效 / 命中理由 / 安全过滤 / 构建可复现性。
不依赖 conda 环境，全部用 .cache/ancient_index.json 或临时文件。
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.ancient_index import SOURCES, _digest, load_index
from agent.models import DiagnosisResult, PatientProfile
from agent.pipeline import run
from agent.rerank import rank_ancient
from agent.store import load_knowledge
from agent.retrieve import Corpus

ROOT = Path(__file__).resolve().parent.parent
KB = load_knowledge()
CORPUS = Corpus()
INDEX_PATH = ROOT / ".cache" / "ancient_index.json"


def _candidate(sid: str = "S-05"):
    from agent.normalize import normalize
    from agent.diagnose import diagnose
    hits = normalize(text="胃脘隐痛，喜温喜按，手脚凉，大便稀", kb=KB)
    return next(c for c in diagnose(hits, KB) if c.syndrome_id == sid)


class TestIndexLoading(unittest.TestCase):
    def test_hashes_match_current_files(self):
        """版本戳算法必须与离线构建脚本一致，否则索引会被误判过期。"""
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        idx = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        for key, path in SOURCES.items():
            self.assertEqual(idx["source_hashes"][key], _digest(path), key)

    def test_load_index_ok(self):
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        idx, status = load_index()
        self.assertIsNotNone(idx)
        self.assertEqual(status, "ok")
        self.assertEqual(len(idx["syndromes"]), len(KB.syndromes["syndromes"]))

    def test_corrupted_index_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ancient_index.json"
            p.write_text("{not json", encoding="utf-8")
            with patch("agent.ancient_index.INDEX_PATH", p):
                idx, status = load_index()
                self.assertIsNone(idx)
                self.assertIn("损坏", status)

    def test_stale_hash_returns_none(self):
        """改动任一源文件哈希，索引应判定过期并回退。"""
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ancient_index.json"
            doc = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            doc["source_hashes"]["syndromes"] = "deadbeefdeadbeef"
            p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            with patch("agent.ancient_index.INDEX_PATH", p):
                idx, status = load_index()
                self.assertIsNone(idx)
                self.assertIn("过期", status)

    def test_missing_source_file_returns_none(self):
        with patch.dict(SOURCES, {"corpus": ROOT / ".cache" / "__not_exist__.jsonl"}):
            idx, status = load_index()
            self.assertIsNone(idx)
            self.assertIn("缺失", status)


class TestRankAncient(unittest.TestCase):
    def test_fallback_when_index_missing(self):
        """索引缺失时回退 BM25，且 trace 写明原因，诊疗不中断。"""
        if not CORPUS.available:
            self.skipTest("未构建语料")
        trace: list[str] = []
        with tempfile.TemporaryDirectory() as d:
            with patch("agent.ancient_index.INDEX_PATH", Path(d) / "no.json"):
                res = rank_ancient(["温中散寒"], _candidate(), KB, CORPUS,
                                   exclude=set(), top_k=2, trace=trace)
        self.assertTrue(any("回退 BM25" in t for t in trace), trace)
        self.assertIsInstance(res, list)

    def test_index_path_has_reasons(self):
        """索引路径下每首候选都必须带命中理由（医生端可解释性）。"""
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        res = rank_ancient(["温中散寒"], _candidate(), KB, CORPUS,
                           exclude=set(), top_k=2)
        self.assertTrue(res, "索引路径应给出候选")
        for c in res:
            self.assertTrue(c.rank_reason, f"{c.name} 缺命中理由")
            self.assertEqual(c.source_kind, "ancient")
            self.assertGreaterEqual(len(c.composition), 3)

    def test_index_respects_exclude(self):
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        all_res = rank_ancient([], _candidate(), KB, CORPUS, exclude=set(), top_k=2)
        if not all_res:
            self.skipTest("该证型无候选")
        excluded = {all_res[0].name}
        res = rank_ancient([], _candidate(), KB, CORPUS, exclude=excluded, top_k=2)
        self.assertFalse(excluded & {c.name for c in res})

    def test_no_toxic_herb_in_candidates(self):
        """大毒药材过滤仍在线侧生效。"""
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        for c in rank_ancient([], _candidate(), KB, CORPUS, exclude=set(), top_k=20):
            for h in c.composition:
                rec = KB.resolve_herb(h)
                if rec:
                    self.assertLess(int(rec.get("toxicity_level", 0)), 3,
                                    f"{c.name} 含大毒药材 {h}")


class TestEndToEnd(unittest.TestCase):
    def test_pipeline_uses_index(self):
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        r = run("胃脘隐痛，喜温喜按，手脚凉，大便稀",
                profile=PatientProfile(), kb=KB, corpus=CORPUS)
        self.assertTrue(any("静态索引" in t for t in r.trace), r.trace)
        self.assertTrue(any(x.formula.source_kind == "ancient"
                            for x in r.recommendations))

    def test_pipeline_survives_missing_index(self):
        """没跑离线构建也能出结果——队友 clone 后不崩。"""
        if not CORPUS.available:
            self.skipTest("未构建语料")
        with tempfile.TemporaryDirectory() as d:
            with patch("agent.ancient_index.INDEX_PATH", Path(d) / "no.json"):
                r = run("胃脘隐痛，喜温喜按，手脚凉，大便稀", kb=KB, corpus=CORPUS)
        self.assertFalse(r.halted)
        self.assertTrue(any("回退 BM25" in t for t in r.trace), r.trace)
        self.assertIsNotNone(r.advice)


if __name__ == "__main__":
    unittest.main()


class TestRelevanceBaseline(unittest.TestCase):
    """锁住人工标注基线：后续改词表/权重导致退化会立刻被发现。"""

    def setUp(self):
        p = ROOT / "eval" / "ancient_relevance.jsonl"
        if not p.exists():
            self.skipTest("未生成标注集")
        self.rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_all_rows_labeled(self):
        self.assertEqual(len(self.rows), 230)
        self.assertTrue(all(r["label"] in {"贴切", "勉强", "无关"} for r in self.rows))
        self.assertTrue(all(r["note"] for r in self.rows))

    def test_index_beats_bm25(self):
        from collections import Counter
        stat = {}
        for impl in ("index", "bm25"):
            sub = [r for r in self.rows if r["impl"] == impl]
            c = Counter(r["label"] for r in sub)
            stat[impl] = (c["无关"] / len(sub), c["贴切"])
        self.assertLess(stat["index"][0], 0.20, "索引 top5 无关率应低于 20%")
        self.assertGreater(stat["index"][1], stat["bm25"][1], "索引贴切数应高于 BM25")
        self.assertLess(stat["index"][0], stat["bm25"][0] * 0.5, "无关率应至少减半")

    def test_every_syndrome_has_relevant_candidate(self):
        covered = {r["syndrome_id"] for r in self.rows
                   if r["impl"] == "index" and r["label"] == "贴切"}
        self.assertEqual(len(covered), 23, f"缺贴切候选: "
                         f"{sorted({r['syndrome_id'] for r in self.rows} - covered)}")

    def test_top2_irrelevant_rate(self):
        sub = [r for r in self.rows if r["impl"] == "index" and r["rank"] <= 2]
        bad = sum(1 for r in sub if r["label"] == "无关")
        self.assertLessEqual(bad, 4, "实际输出 top2 的无关条目不应增加")


class TestExtendedCandidatePool(unittest.TestCase):
    """TOP_N 扩到 100 后：覆盖池扩大、默认输出不变、候选可按需展开。"""

    def test_pool_covers_more_formulas(self):
        if not INDEX_PATH.exists():
            self.skipTest("未构建静态索引")
        idx = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(idx["top_n"], 100)
        names = {c["name"] for v in idx["syndromes"].values()
                 for c in v["candidates"]}
        self.assertGreaterEqual(len(names), 500, "扩池后去重方剂应显著多于 225 首")
        for sid, v in idx["syndromes"].items():
            self.assertGreaterEqual(len(v["candidates"]), 50, sid)

    def test_default_top2_unchanged_and_expandable(self):
        text = "胃脘隐痛，喜温喜按，手脚凉，大便稀"
        base = run(text)
        expanded = run(text, top_k_ancient=10)
        pick = lambda r: [x.formula.name for x in r.recommendations
                          if x.formula.source_kind == "ancient"]
        a, b = pick(base), pick(expanded)
        self.assertEqual(len(a), 2, "默认仍是 2 首，严谨辨证论治路径输出不变")
        self.assertGreaterEqual(len(b), 5, "扩大的候选池应可按需访问")
        self.assertEqual(a, b[:2], "展开不得改变前两名的排序")


class TestBM25Determinism(unittest.TestCase):
    """bm25 对照侧曾因 set 迭代顺序跨进程漂移，锁住跨 hash seed 一致性。"""

    CODE = """
import json
from agent.store import load_knowledge
from agent.retrieve import Corpus
from agent.normalize import normalize
from agent.diagnose import diagnose
from agent.rerank import build_query, _rank_ancient_bm25
kb = load_knowledge(); corpus = Corpus()
hits = normalize(text='胃脘隐痛，喜温喜按，手脚凉，大便稀', kb=kb)
top = next(c for c in diagnose(hits, kb) if c.syndrome_id == 'S-05')
q = build_query(top, hits, kb)
res = _rank_ancient_bm25(q, top, kb, corpus, set(), top_k=5, pool=60)
print(json.dumps([c.name for c in res], ensure_ascii=False))
"""

    def test_same_result_across_hash_seed(self):
        import os
        import subprocess
        import sys

        def out(seed: int) -> str:
            env = dict(os.environ, PYTHONHASHSEED=str(seed))
            p = subprocess.run([sys.executable, "-c", self.CODE], cwd=str(ROOT),
                               env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            return p.stdout.strip()

        self.assertEqual(out(0), out(7))
