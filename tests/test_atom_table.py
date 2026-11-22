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


class LexicalBigramTest(unittest.TestCase):
    """字面通路的 2-gram 只在段内取。

    两个曾经的坑：
    1. 描述用空格拼成整串再切 gram，跨段会产出「满胃」这类噪声词对；
       用户输入里带空格时同理（「胃 脘」会多出带空格的 gram）。
    2. 名称重复三次想「抬权重」，但 `_bigrams` 返回 set —— 重复被集合抹掉，
       真正生效的只有跨段噪声。
    """

    def test_space_does_not_create_cross_segment_grams(self) -> None:
        from agent.atom_shortlist import _bigrams

        self.assertEqual(_bigrams("胃脘 痞满"), {"胃脘", "痞满"})
        self.assertEqual(_bigrams("胃脘，痞满"), {"胃脘", "痞满"})

    def test_user_spaces_do_not_change_the_grams(self) -> None:
        from agent.atom_shortlist import _bigrams

        self.assertEqual(_bigrams("胃脘痞满，口苦"), _bigrams("胃脘痞满 口苦"))
        self.assertEqual(_bigrams("胃 脘 痞 满"), set())      # 单字段不成 gram

    def test_repeating_name_is_a_noop(self) -> None:
        from agent.atom_shortlist import _bigrams

        self.assertEqual(_bigrams(["胃脘痞满"] * 3), _bigrams(["胃脘痞满"]))

    def test_parts_are_not_joined(self) -> None:
        from agent.atom_shortlist import _bigrams

        b = _bigrams(["舌淡", "舌质淡白"])
        self.assertIn("舌淡", b)
        self.assertNotIn("淡舌", b)                           # 跨段词对

    def test_descriptor_parts_cover_name_definition_colloquial(self) -> None:
        from agent.atom_shortlist import _lex_parts

        parts = _lex_parts({"name": "胃脘痞满", "definition": "胃部痞塞胀满",
                            "colloquial": ["胃里堵得慌"]})
        self.assertEqual(parts[0], "胃脘痞满")
        self.assertIn("胃里堵得慌", parts)


class LexicalRankTest(unittest.TestCase):
    """字面通路（段内 2-gram + BM25）不依赖编码器，可直接测排序。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kb = load_knowledge()

    def test_colloquial_phrase_hits_its_atom(self) -> None:
        from agent.atom_shortlist import lex_rank

        self.assertEqual(lex_rank("胃里堵得慌", self.kb, k=1), ["胃脘痞满"])

    def test_single_char_segments_leave_nothing_for_lexical(self) -> None:
        from agent.atom_shortlist import lex_rank

        # 一字一空格的输入不产生 2-gram，交给语义通路兜底
        self.assertEqual(lex_rank("胃 脘 痞 满", self.kb), [])

    def test_k_limits_the_list(self) -> None:
        from agent.atom_shortlist import lex_rank

        self.assertEqual(len(lex_rank("胃里堵得慌，吃一点就胀", self.kb, k=5)), 5)
