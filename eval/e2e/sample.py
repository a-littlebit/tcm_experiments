"""端到端评测集构造：从判据采样，gold 由构造保证。

为什么要"采样 + 自检"而不是"让 LLM 自由生成"
------------------------------------------
自由生成需要人工标注证型，而标注歧义（脾虚气滞 vs 脾胃湿热）会直接污染评测。
反过来做：先从某证型的判据里挑出满足门槛的项，**证型在这一步就确定了**，
再让模型把这些项改写成患者口语。生成侧不需要知道证型，也就不可能"背课文"。

采样的两个坑
------------
1. **原子去重**：两个判据项可能落在同一个原子上（如「胃脘痞满」与「腹痛」都含
   L1-S050），计项时只算一项，m 会少算。所以必须采完立刻用 `diagnose` 验一遍。
2. **S-09 永远 confirmed 不了**：它只有 1 项可用次症（另一项无对应原子），
   达不到 min_secondary=2。构造端直接跳过，不制造"注定失败"的样本。

输出：`eval/e2e/sampled.json`，每条含目标证型、被选中的判据项、对应原子、自检结果。
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from agent.diagnose import diagnose  # noqa: E402
from agent.models import SymptomHit  # noqa: E402
from agent.store import load_knowledge  # noqa: E402

PER_SYNDROME = 5
MAX_TRIES = 400
SEED = 20261115


def _items(syn: dict, kind: str, kb) -> list[dict]:
    out = []
    for it in syn[kind]:
        alts = it.get("alternatives") or []
        atoms = [a for r in alts
                 for a in ([r["atom"]] if "atom" in r else kb.groups[r["group"]]["atoms"])]
        if atoms:
            out.append({"text": it["text"], "atoms": atoms})
    return out


def _confirm_count(atoms: list[str], kb) -> list[str]:
    hits = [SymptomHit(atom_id=a, name=kb.atom(a)["name"], source="text",
                       confidence=1.0, match="exact") for a in atoms]
    return [c.syndrome_id for c in diagnose(hits, kb) if c.tier == "confirmed"]


def main() -> int:
    kb = load_knowledge()
    rng = random.Random(SEED)
    out: list[dict] = []
    skipped: list[str] = []

    for syn in kb.syndromes["syndromes"]:
        gate = syn.get("gate") or {}
        need_p = gate.get("min_primary", 2)
        need_s = gate.get("min_secondary", 2)
        prim = _items(syn, "primary", kb)
        sec = _items(syn, "secondary", kb)
        if len(prim) < need_p or len(sec) < need_s:
            skipped.append(f"{syn['id']}（判据项不足 {len(prim)}/{len(sec)}）")
            continue

        picked: list[dict] = []
        tries = 0
        while len(picked) < PER_SYNDROME and tries < MAX_TRIES:
            tries += 1
            px = rng.sample(prim, need_p)
            sx = rng.sample(sec, need_s)
            atoms = sorted({a for it in px + sx for a in it["atoms"]})
            if not (4 <= len(atoms) <= 8):
                continue
            confirmed = _confirm_count(atoms, kb)
            if syn["id"] not in confirmed:
                continue                      # 原子去重后不达标，重采
            # 优先"只确认目标证型"的样本，避免构造出多证并存的歧义样本
            if len(confirmed) > 1 and len(picked) < PER_SYNDROME - 1:
                continue
            picked.append({
                "id": f"{syn['id']}-{len(picked) + 1}",
                "target": syn["id"],
                "target_name": syn["name"],
                "primary": [it["text"] for it in px],
                "secondary": [it["text"] for it in sx],
                "atoms": atoms,
                "confirmed_by": confirmed,
                "ambiguous": len(confirmed) > 1,
            })

        if len(picked) < PER_SYNDROME:
            skipped.append(f"{syn['id']}（只采到 {len(picked)} 条）")
        out.extend(picked)

    path = ROOT / "eval" / "e2e" / "sampled.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    amb = sum(1 for r in out if r["ambiguous"])
    print(f"采样 {len(out)} 条（{len(out) / PER_SYNDROME:.1f} 条/证型），其中多证并存 {amb} 条")
    print(f"跳过：{skipped or '无'}")
    print(f"写出 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
