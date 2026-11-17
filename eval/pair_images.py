# -*- coding: utf-8 -*-
"""端到端评测第一步：给每个 case 配一张真实舌头照片，并跑视觉模型。

为什么需要配图：`eval/cases.jsonl` 里 29 个 case 带的是**金标准舌象原子**，
没有图片。要测"视觉误差会不会把辨证带偏"，必须给每个 case 找一张图，
让模型自己去认。

配对规则（事先定死，不看结果调）：
  1. 候选池只用留出集：TongueDx test(895)、TMC test(976)、手机留出(1661)
     —— 训练时都未参与，baidu 因无可靠阴性被排除
  2. 距离 = 金标准原子集 与 图片标注集 的对称差，图片表达不了的原子按"缺失"计 1
  3. 每例取距离最小的 5 张，固定随机种子；距离记为 d
  4. 输出 eval/e2e_pairs.jsonl，供 e2e_eval.py（uv 环境）三臂评测

    /d/workspace/env/miniconda3/envs/py310/python.exe eval/pair_images.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, r"D:/workspace/tongue-train/src")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import (TongueDataset, build_samples, from_tonguedx,  # noqa: E402
                  from_train4, tonguedx_test_ids)
from model import TongueNet  # noqa: E402
from schema import AXES, BINARIES  # noqa: E402
from train import Cfg, split  # noqa: E402

T4 = Path(r"D:/workspace/src/tcm/model/tongue")
SPLIT = Path(r"D:/workspace/tongue-train/configs/phone_split.json")
CKPT = Path(r"D:/workspace/tongue-train/out/v17_tdx/model.pt")
OUT = ROOT / "eval" / "e2e_pairs.jsonl"
K_PER_CASE = 5

# 图片能表达哪些原子（标注意义下的"已知"集合）
EXPRESSIBLE = {
    "tonguedx": {"L1-T002", "L1-T013", "L1-T014", "L1-T016", "L1-T017",
                 "L1-T007", "L1-T008", "L1-T010", "L1-T012"},
    "tmc": {"L1-T001", "L1-T002", "L1-T003", "L1-T005", "L1-T013", "L1-T014",
            "L1-T015", "L1-T007", "L1-T019", "L1-T008", "L1-T011", "L1-T012",
            "L1-T020"},
    "phone": {"L1-T007", "L1-T008", "L1-T009", "L1-T010"},
}


def pos_atoms(s) -> set[str]:
    """图片标注为"有"的原子集合。"""
    out = set()
    for ax, ids in AXES.items():
        v = s.axes.get(ax)
        if v is not None:
            out.add(ids[v])
    for a in BINARIES:
        if s.bins.get(a) == 1:
            out.add(a)
    return out


def build_pool():
    cfg = Cfg(sources=("baidu", "tmc", "train4"))
    _, _, te = split(build_samples(cfg), cfg)
    subj = set(json.loads(SPLIT.read_text(encoding="utf-8"))["test_subjects"])
    pools = {
        "tonguedx": from_tonguedx(only_ids=tonguedx_test_ids()),
        "tmc": [s for s in te if s.source == "tmc"],
        "phone": [s for s in from_train4(T4, phone=True)
                  if Path(s.path).stem.split("_")[0] in subj],
    }
    return pools


def main() -> None:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location=device)
    net = TongueNet().to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    size = int((ck.get("cfg") or {}).get("size", 224))

    pools = build_pool()
    # 预计算每张图的阳性原子集
    for name, rows in pools.items():
        for s in rows:
            s._pos = pos_atoms(s)  # type: ignore[attr-defined]

    cases = [json.loads(l) for l in
             (ROOT / "eval" / "cases.jsonl").open(encoding="utf-8") if l.strip()]
    cases = [c for c in cases if c.get("modality")]
    print(f"参与配图的 case：{len(cases)}")

    records = []
    dist_hist: dict[int, int] = {}
    for c in cases:
        gold = {a["atom_id"] for a in c["modality"] if a["source"] == "tongue"}
        cands = []
        for name, rows in pools.items():
            exp = EXPRESSIBLE[name]
            for s in rows:
                pos = s._pos  # type: ignore[attr-defined]
                # 只在图片能表达的范围内比较；表达不了的按缺失 +1 计
                comparable = gold & exp
                d = len(comparable ^ (pos & exp)) + len(gold - exp)
                cands.append((d, name, s))
        cands.sort(key=lambda t: (t[0], t[1], t[2].path))
        picked = cands[:K_PER_CASE]
        dist_hist[picked[0][0]] = dist_hist.get(picked[0][0], 0) + 1
        for rank, (d, name, s) in enumerate(picked):
            records.append({"case_id": c["id"], "rank": rank, "d": d,
                            "pool": name, "image": s.path,
                            "gold": sorted(gold)})

    print("最优匹配的距离分布：", dict(sorted(dist_hist.items())))

    # 一次批量跑完所有被选中的图
    uniq = {}
    for r in records:
        uniq.setdefault(r["image"], None)
    rows = []
    for img in uniq:
        # 用 path 反查 Sample
        for name, pool in pools.items():
            for s in pool:
                if s.path == img:
                    rows.append(s)
                    break
    dl = DataLoader(TongueDataset(rows, False, size, preload=True),
                    batch_size=32, shuffle=False)
    if len(dl.dataset) != len(uniq):
        print(f"[警告] 反查丢了样本：{len(dl.dataset)}/{len(uniq)}")
    probs = []
    with torch.no_grad():
        for x, _ in dl:
            o = net(x.to(device))
            batch = []
            for i in range(x.shape[0]):
                ax = {a: int(o[f"axis:{a}"][i].argmax()) for a in AXES}
                bn = {a: float(torch.sigmoid(o[f"bin:{a}"][i])) for a in BINARIES}
                batch.append((ax, bn))
            probs += batch
    pred_by_img = {}
    for (ax, bn), img in zip(probs, [s.path for s in dl.dataset.samples]):
        atoms = []
        for a, idx in ax.items():
            aid = AXES[a][idx]
            if aid == "L1-T998":      # 非腻是占位，不是原子
                continue
            atoms.append({"atom_id": aid, "source": "tongue",
                          "confidence": 0.99})
        for a, v in bn.items():
            if v >= 0.5:
                atoms.append({"atom_id": a, "source": "tongue",
                              "confidence": round(v, 4)})
        pred_by_img[img] = atoms

    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            r["pred_atoms"] = pred_by_img.get(r["image"], [])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"已写 {OUT}（{len(records)} 条）")


if __name__ == "__main__":
    main()
