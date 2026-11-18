# -*- coding: utf-8 -*-
"""为端到端评测生成配对种子：先定图片，再按图片的完整标签集生成 case。

原方案的死结：case 只写 2–3 个舌象原子，而图片正例常有 5–8 个，
对称差永远不为 0，d=0 只是巧合。

这里反过来：**先选图，case 的舌象原子集就等于该图的全部正例**，d 恒为 0。
每张图再按它的舌象标签判断能支持哪个证型，交给后续生成文本。

    uv run python eval/make_e2e_seeds.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"D:/workspace/src/tongue-train/src")

from data import (build_samples, from_tonguedx, from_train4,  # noqa: E402
                  tonguedx_test_ids)
from schema import AXES, BINARIES  # noqa: E402
from train import Cfg, split  # noqa: E402

OUT = ROOT / "eval" / "e2e_seeds.jsonl"
T4 = Path(r"D:/workspace/src/tcm/model/tongue")
SPLIT = Path(r"D:/workspace/src/tongue-train/configs/phone_split.json")
PER_SYNDROME = 12

# 5 个 FD 证型的舌象硬判据（来自 knowledge/syndromes.json）
REQ = {
    "S-01": {"color": {"L1-T002"}, "coat": {"L1-T014"}, "shape": set(),
             "must": {"L1-T014"}},
    "S-02": {"color": {"L1-T002"}, "coat": {"L1-T013", "L1-T016"}, "shape": set()},
    "S-03": {"color": {"L1-T001"}, "coat": {"L1-T013", "L1-T016"}, "shape": set()},
    "S-04": {"color": {"L1-T003"}, "coat": {"L1-T014", "L1-T017", "L1-T018"},
             "shape": set(), "must": {"L1-T014"}},
    "S-05": {"color": {"L1-T002"}, "coat": {"L1-T013"}, "shape": set()},
}
CONFLICT = {  # 舌色互斥
    "L1-T001": {"L1-T002", "L1-T003", "L1-T005", "L1-T004"},
    "L1-T002": {"L1-T001", "L1-T003", "L1-T005", "L1-T004"},
    "L1-T003": {"L1-T001", "L1-T002", "L1-T005", "L1-T004"},
}


def positives(s) -> set[str]:
    out = set()
    for ax, ids in AXES.items():
        v = s.axes.get(ax)
        if v is not None:
            aid = ids[v]
            if aid != "L1-T998":
                out.add(aid)
    for a in BINARIES:
        if s.bins.get(a) == 1:
            out.add(a)
    return out


def main() -> None:
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)
    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    pools = {
        # 百度集只有阳性标注，但这里只取"正例集合"，不需要阴性，
        # 而它是唯一能提供「舌淡红 / 舌绛 / 灰黑苔」的来源
        "baidu": [s for s in te if s.source == "baidu"],
        "tmc": [s for s in te if s.source == "tmc"],
        "tonguedx": from_tonguedx(only_ids=tonguedx_test_ids()),
        "phone": [s for s in from_train4(T4, phone=True)
                  if Path(s.path).stem.split("_")[0] in subj],
    }

    picked: dict[str, list] = {k: [] for k in REQ}
    used: set[str] = set()
    for name, rows in pools.items():
        for s in rows:
            if len(picked["S-01"]) >= PER_SYNDROME and all(
                    len(v) >= PER_SYNDROME for v in picked.values()):
                break
            pos = positives(s)
            if not pos or len(pos) > 6:
                continue                      # 只取舌象不太杂的图，便于写病史
            for sid, req in REQ.items():
                if len(picked[sid]) >= PER_SYNDROME:
                    continue
                # 单池不得超过一半，避免整个证型都来自同一来源
                if sum(1 for r in picked[sid] if r["pool"] == name) >= PER_SYNDROME // 2:
                    continue
                if not req["color"] <= pos:
                    continue
                # 苔类不强制齐全（TMC 不标苔薄、TongueDx 不标苔腻），
                # 但**关键的苔色必须对**：S-04 要苔黄，不能拿苔白充数。
                if not (req["coat"] & pos):
                    continue
                if req.get("must") and not req["must"] <= pos:
                    continue
                bad = CONFLICT.get(next(iter(req["color"])), set())
                if pos & bad:
                    continue
                if s.path in used:
                    continue
                used.add(s.path)
                picked[sid].append({"syndrome": sid, "image": s.path,
                                    "pool": name, "atoms": sorted(pos)})
                break

    with OUT.open("w", encoding="utf-8") as f:
        for sid, rows in picked.items():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for sid, rows in picked.items():
        print(f"{sid}: {len(rows)} 条  池={dict(Counter(r['pool'] for r in rows))}")
    print(f"共 {sum(len(v) for v in picked.values())} 条 → {OUT}")


if __name__ == "__main__":
    main()
