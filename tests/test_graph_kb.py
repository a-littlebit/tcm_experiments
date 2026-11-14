"""GraphKnowledge 与 JSON Knowledge 的逐字段等价测试。"""

from __future__ import annotations

import os
import unittest

from agent.store import load_knowledge


def _graph_ready() -> bool:
    if not os.environ.get("NEO4J_PASSWORD"):
        return False
    try:
        from agent.graph_kb import cypher
        cypher("MATCH (m:TCM_Meta) RETURN count(m) AS c")
        return True
    except Exception:
        return False


@unittest.skipUnless(_graph_ready(), "需 NEO4J_PASSWORD 且已导入 TCM_ 快照")
class TestGraphKnowledge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent.graph_kb import GraphKnowledge
        cls.g = GraphKnowledge()
        cls.j = load_knowledge()

    def test_resolve_herb_equivalent(self):
        for name in ("半夏", "炙甘草", "党参", "茯苓", "姜半夏", "制附子",
                     "谷芽", "不存在的药"):
            self.assertEqual(self.g.resolve_herb(name), self.j.resolve_herb(name), name)

    def test_canonical_herb_equivalent(self):
        for name in ("半夏", "炙甘草", "姜半夏", "制附子", "不存在的药"):
            self.assertEqual(self.g.canonical_herb(name), self.j.canonical_herb(name), name)

    def test_term_index_equivalent(self):
        self.assertEqual(self.g.term_index, self.j.term_index)

    def test_pattern_index_equivalent(self):
        self.assertEqual(
            [(p.pattern, aid) for p, aid in self.g.pattern_index],
            [(p.pattern, aid) for p, aid in self.j.pattern_index],
        )

    def test_symptoms_groups_safety_equivalent(self):
        self.assertEqual(self.g.symptoms, self.j.symptoms)
        self.assertEqual(self.g.groups, self.j.groups)
        self.assertEqual(self.g.atom("L1-S003"), self.j.atom("L1-S003"))
        self.assertEqual(self.g.recognition_cap("L1-S003"),
                         self.j.recognition_cap("L1-S003"))

    def test_alias_table_not_loaded_into_meta(self):
        """13,516 条别名不进 Meta.herbs，这是内存下降的主要来源之一。"""
        self.assertNotIn("name_resolution", self.g.herbs)


if __name__ == "__main__":
    unittest.main()
