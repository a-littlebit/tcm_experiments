# -*- coding: utf-8 -*-
"""用舌象模型的实测结果覆写 `recognition_cap`。

`etl/build_l1.py` 只写初始值（那是旧 15 标签模型时代的估计），
真实能力必须以模型评估结果为准。本脚本读双模型方案导出的
`dual_caps.json`，回写 `knowledge/l1_symptoms.json`。

顺序很重要：`build_l1.py` 会重写整个文件，所以每次重建知识层后都要再跑一次本脚本。

    uv run python etl/derive_caps.py            # 预演，只看差异
    uv run python etl/derive_caps.py --write    # 真正写入

cap 的含义（与主设计文档 4.2 节一致）：
    1.0 可识别   0.5 弱证据   0.0 不可识别
它只用于多模态来源的证据；患者自述/点选的证据按 1.0 计，不受此处影响。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KB_PATH = ROOT / "knowledge" / "l1_symptoms.json"


def _caps_path() -> Path:
    from agent.tongue_infer import model_dir

    return model_dir() / "dual_caps.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", help="dual_caps.json 路径（默认取 TCM_TONGUE_DIR）")
    ap.add_argument("--write", action="store_true", help="写入知识库（默认只预演）")
    args = ap.parse_args()

    caps_file = Path(args.caps) if args.caps else _caps_path()
    if not caps_file.exists():
        sys.exit(f"找不到 {caps_file}（用 --caps 指定，或先跑舌象训练项目导出）")
    payload = json.loads(caps_file.read_text(encoding="utf-8"))
    caps: dict[str, float] = payload.get("caps", payload)

    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    items = kb["symptoms"]
    changed, same, unknown = [], 0, []

    for s in items:
        if s.get("axis") != "舌象":
            continue
        atom = s["id"]
        if atom not in caps:
            # 当前模型没有这个输出头（如舌尖边红/苔燥/地图舌）→ 不可识别。
            # 保持旧值会让管道以为模型能识别，实际永远不会输出该项。
            old = float(s.get("recognition_cap", 0.0))
            if abs(old) > 1e-9:
                changed.append((atom, s["name"], old, 0.0))
                s["recognition_cap"] = 0.0
                s["cap_basis"] = ("当前双分辨率模型无对应输出头，cap=0。"
                                  "由 etl/derive_caps.py 覆写。")
            unknown.append(atom)
            continue
        old = float(s.get("recognition_cap", 0.0))
        new = float(caps[atom])
        if abs(old - new) < 1e-9:
            same += 1
            continue
        changed.append((atom, s["name"], old, new))
        s["recognition_cap"] = new
        s["cap_basis"] = (f"双分辨率模型（224+384）实测：cap={new}。"
                          f"由 etl/derive_caps.py 依据 {caps_file.name} 覆写；"
                          f"原值 {old} 为旧 15 标签模型时代的估计。")

    print(f"cap 表：{caps_file}")
    print(f"cap 表 {len(caps)} 项：变更 {len(changed)}、不变 {same}、"
          f"无输出头 {len(unknown)}")
    if changed:
        print(f"\n{'原子':10s}{'名称':8s}{'原值':>6s}{'新值':>6s}  方向")
        for atom, name, old, new in sorted(changed, key=lambda x: x[0]):
            arrow = "↑" if new > old else "↓"
            print(f"{atom:10s}{name:8s}{old:6.1f}{new:6.1f}  {arrow}")
    if unknown:
        print(f"\n知识库有、cap 表没有（模型无对应输出头，已置 0）：{unknown}")

    if not args.write:
        print("\n（预演模式，未写入。加 --write 生效）")
        return
    KB_PATH.write_text(json.dumps(kb, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    print(f"\n已写入 {KB_PATH}")


if __name__ == "__main__":
    main()
