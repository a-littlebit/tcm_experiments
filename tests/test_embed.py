"""embed 只做一件事：进程内复用一个 bge 编码器。

没有 torch 的环境必须抛 ImportError 而不是返回 None ——
调用方（atom_shortlist / ancient_semantic）靠捕获异常来判定"不可用"，
返回 None 会让它们以为编码成功但拿到空向量。
"""

from __future__ import annotations

import unittest

from agent import embed


class EmbedTest(unittest.TestCase):
    def test_model_name_is_pinned(self) -> None:
        self.assertEqual(embed.MODEL_NAME, "BAAI/bge-small-zh-v1.5")

    def test_encoder_is_singleton(self) -> None:
        """两次调用必须返回同一个对象，否则会重复加载 2GB 模型。"""
        try:
            a = embed.encoder()
        except ImportError:
            self.skipTest("无 sentence-transformers")
        b = embed.encoder()
        self.assertIs(a, b)

    def test_shortlist_shares_the_same_encoder(self) -> None:
        """短清单与召回必须共用一份权重，不能各加载一次。"""
        from agent import atom_shortlist

        try:
            a = atom_shortlist._encoder()
        except ImportError:
            self.skipTest("无 sentence-transformers")
        self.assertIs(a, embed.encoder())


if __name__ == "__main__":
    unittest.main()
