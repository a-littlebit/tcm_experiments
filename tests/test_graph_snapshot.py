"""确定性快照（L1）的验收测试。"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "graph" / "snapshot"


class TestSnapshot(unittest.TestCase):
    def test_manifest_and_counts(self):
        m = json.loads((SNAP / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["counts"]["formula"], 20989)
        corpus = [json.loads(l) for l in
                  (ROOT / ".cache" / "corpus.jsonl").read_text(
                      encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(m["counts"]["source"],
                         len({d["source"] for d in corpus}))
        self.assertEqual(m["counts"]["herb"], 707)
        # 101 = 原 95 + 2026-11-18 新增的 6 个脉象原子（P005–P010，承接脉象仪）
        self.assertEqual(m["counts"]["atom"], 101)
        self.assertEqual(m["counts"]["syndrome"], 23)
        idx = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(
            encoding="utf-8"))
        expect = sum(1 for v in idx["syndromes"].values()
                     for c in v["candidates"] if c.get("strong"))
        self.assertEqual(m["counts"]["matches"], expect)
        self.assertEqual(m["counts"]["candidates"],
                         sum(len(v["candidates"]) for v in idx["syndromes"].values()) - expect)
        self.assertEqual(m["counts"]["alias_count"], 13516)
        for rel, digest in m["source_hashes"].items():
            p = ROOT / rel
            self.assertTrue(p.exists(), rel)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest()[:16], digest, rel)

    def test_deterministic_across_hash_seed(self):
        code = (
            "import sys; sys.path.insert(0, {root!r}); "
            "from graph.export_snapshot import export; "
            "export(sys.argv[1])"
        ).format(root=str(ROOT))
        outs = []
        for seed in ("0", "7"):
            with tempfile.TemporaryDirectory() as d:
                env = dict(os.environ, PYTHONHASHSEED=seed)
                r = subprocess.run(
                    [sys.executable, "-c", code, d], cwd=str(ROOT), env=env,
                    capture_output=True, text=True,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                files = sorted(Path(d).glob("*.jsonl"))
                self.assertGreater(len(files), 10)
                outs.append(hashlib.sha256(
                    b"".join(f.read_bytes() for f in files)
                ).hexdigest())
        self.assertEqual(outs[0], outs[1], "不同 PYTHONHASHSEED 下导出必须字节一致")

    def test_every_formula_id_stable(self):
        lines = (SNAP / "nodes_formula.jsonl").read_text(encoding="utf-8").splitlines()
        ids = [json.loads(l)["formula_id"] for l in lines if l.strip()]
        self.assertEqual(len(ids), 20989)
        self.assertEqual(len(set(ids)), 20989)
        self.assertEqual(ids, sorted(ids), "快照须按 formula_id 排序")

    def test_matches_edges_carry_scores(self):
        lines = (SNAP / "edges_matches.jsonl").read_text(encoding="utf-8").splitlines()
        idx = json.loads((ROOT / ".cache" / "ancient_index.json").read_text(
            encoding="utf-8"))
        expect = sum(1 for v in idx["syndromes"].values()
                     for c in v["candidates"] if c.get("strong"))
        self.assertEqual(len(lines), expect)
        row = json.loads(lines[0])
        for k in ("syndrome_id", "formula_id", "rank", "sem", "lex", "comp",
                  "auth", "total", "reasons", "function", "composition"):
            self.assertIn(k, row)

    def test_meta_contains_original_dicts(self):
        meta = {}
        for line in (SNAP / "nodes_meta.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta[r["key"]] = json.loads(r["payload"])
        self.assertEqual(set(meta), {"l1", "syndromes", "safety", "herbs", "function_map"})
        self.assertEqual(len(meta["l1"]["symptoms"]), 101)
        self.assertEqual(len(meta["syndromes"]["syndromes"]), 23)
        self.assertNotIn("name_resolution", meta["herbs"])


if __name__ == "__main__":
    unittest.main()
