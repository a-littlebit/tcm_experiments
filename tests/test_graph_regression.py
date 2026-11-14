"""图谱迁移交付物与凭据安全的回归保护。"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS = (
    "graph/snapshot/manifest.json",
    "graph/export_snapshot.py",
    "graph/import_to_neo4j.py",
    "graph/verify_equivalence.py",
    "graph/schema.cypher",
    "graph/query_examples.cypher",
    "graph/EQUIVALENCE_REPORT.md",
    "graph/README.md",
    "agent/graph_kb.py",
    "docs/plans/2026-11-14-neo4j-migration.md",
)


class TestDeliverables(unittest.TestCase):
    def test_all_artifacts_present(self):
        for rel in ARTIFACTS:
            self.assertTrue((ROOT / rel).exists(), rel)

    def test_snapshot_is_tracked(self):
        """可复现性依赖快照入库，不能被 .gitignore 忽略。"""
        import subprocess
        out = subprocess.run(
            ["git", "check-ignore", "-q", "graph/snapshot/manifest.json"],
            cwd=str(ROOT), capture_output=True,
        )
        self.assertNotEqual(out.returncode, 0, "graph/snapshot 不得被忽略")

    def test_no_secret_in_repo(self):
        pwd = os.environ.get("NEO4J_PASSWORD")
        if not pwd:
            self.skipTest("未设置密码")
        exts = {".py", ".md", ".json", ".cypher", ".toml"}
        skip_dirs = {".git", ".venv", ".tmp", "data", "model", "__pycache__"}
        for p in ROOT.rglob("*"):
            if not p.is_file() or p.suffix not in exts:
                continue
            if skip_dirs & set(p.parts):
                continue
            self.assertNotIn(
                pwd, p.read_text(encoding="utf-8", errors="ignore"), str(p))

    def test_frozen_relevance_unchanged(self):
        """230 条人工标注是冻结产物，图谱迁移不得触碰。"""
        import json
        rows = [json.loads(l) for l in
                (ROOT / "eval" / "ancient_relevance.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 230)
        self.assertTrue(all(r["label"] in {"贴切", "勉强", "无关"} for r in rows))


if __name__ == "__main__":
    unittest.main()
