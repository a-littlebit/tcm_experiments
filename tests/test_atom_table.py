"""原子表渲染与短清单的结构性测试（不联网、不加载模型）。

这一层守着三条不变量：
1. 95 个症状名称全局唯一 —— LLM 用名称当标识，重名即歧义。
2. 表标题与实际格式一致 —— 早期把标题写死成「编号 | 名称 | 定义」，
   换紧凑格式后标题与内容矛盾。
3. 短清单必须包含修饰类原子，且顺序确定。
"""

from __future__ import annotations

import unittest

from agent.atom_llm import _SYSTEM, atom_table, query_atoms
from agent.atom_shortlist import build, _modifier_names
from agent.store import load_knowledge


class FakeEncoder:
    """确定性的假编码器：按字符分桶计数，足够驱动 top-k 且可复现。"""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts, normalize_embeddings: bool = True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        out = []
        for t in items:
            v = [0.0] * self.dim
            for ch in str(t):
                v[ord(ch) % self.dim] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


class AtomTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_names_unique(self) -> None:
        names = [s["name"] for s in self.kb.l1["symptoms"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(self.kb.name_index), len(names))

    def test_header_matches_compact_format(self) -> None:
        lines = atom_table(self.kb).splitlines()
        self.assertEqual(lines[0], "症状清单（名称）：")
        for row in lines[1:]:
            self.assertNotIn("｜", row)
            self.assertNotIn("|", row)

    def test_header_matches_defs_format(self) -> None:
        lines = atom_table(self.kb, with_defs=True).splitlines()
        self.assertEqual(lines[0], "症状清单（名称 | 定义）：")
        self.assertTrue(all("｜" in row for row in lines[1:]))

    def test_rows_follow_kb_order(self) -> None:
        rows = atom_table(self.kb).splitlines()[1:]
        expect = [s["name"] for s in query_atoms(self.kb)]
        self.assertEqual(rows, expect)

    def test_names_filter(self) -> None:
        names = ["纳呆", "胃脘痞满"]
        rows = atom_table(self.kb, names=names).splitlines()[1:]
        self.assertEqual(set(rows), set(names))
        self.assertEqual(rows, [n for n in rows if n in names])

    def test_no_dead_rule_about_marked(self) -> None:
        """「已标」提示已删除，规则里不能再留它的说明。"""
        self.assertNotIn("已标", _SYSTEM)

    def test_output_schema_uses_name(self) -> None:
        self.assertIn('"atom"', _SYSTEM)
        self.assertNotIn("atom_id", _SYSTEM)


class ShortlistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()
        cls.enc = FakeEncoder()

    def test_contains_modifier_atoms(self) -> None:
        names = build("吃完就鼓包", self.kb, encoder=self.enc)
        self.assertIsNotNone(names)
        for m in _modifier_names(self.kb):
            self.assertIn(m, names)

    def test_returns_kb_order(self) -> None:
        names = build("吃完就鼓包，胸口火辣辣", self.kb, encoder=self.enc)
        order = {s["name"]: i for i, s in enumerate(query_atoms(self.kb))}
        self.assertEqual(names, sorted(names, key=lambda n: order[n]))

    def test_all_names_exist(self) -> None:
        names = build("胃里堵得慌", self.kb, encoder=self.enc)
        for n in names:
            self.assertIn(n, self.kb.name_index)

    def test_empty_text_returns_none(self) -> None:
        self.assertIsNone(build("", self.kb, encoder=self.enc))

    def test_encoder_failure_returns_none(self) -> None:
        class Broken:
            def encode(self, *a, **kw):
                raise RuntimeError("no model")
        self.assertIsNone(build("胃里堵得慌", self.kb, encoder=Broken()))


if __name__ == "__main__":
    unittest.main()
