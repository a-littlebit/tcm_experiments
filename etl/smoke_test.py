"""知识层冒烟测试：用设计文档 4.2 节的演算示例验证三份文件能正确串联。

断言：以「纳呆、疲乏、便溏、胃脘痞满 + 舌淡、苔薄白、脉细弦」为输入时，
      脾虚气滞证应判为 confirmed，且得分 0.79（误差 0.005 内）。

运行
----
    uv run python etl/smoke_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KN = ROOT / "knowledge"


def load(name: str) -> dict:
    return json.loads((KN / name).read_text(encoding="utf-8"))


def main() -> int:
    l1 = {s["id"]: s for s in load("l1_symptoms.json")["symptoms"]}
    sy = load("syndromes.json")
    groups = sy["groups"]

    patient = {
        "L1-S008",  # 纳呆
        "L1-S022",  # 疲乏
        "L1-S014",  # 便溏
        "L1-S001",  # 胃脘痞满
        "L1-T002",  # 舌淡
        "L1-T013",  # 苔白
        "L1-T016",  # 苔薄
        "L1-P001",  # 脉弦
        "L1-P002",  # 脉细
    }

    def satisfied(ref: dict) -> bool:
        if "atom" in ref:
            return ref["atom"] in patient
        return any(a in patient for a in groups[ref["group"]]["atoms"])

    def item_cap(atoms: list[str]) -> float:
        return min(l1[a]["recognition_cap"] for a in atoms)

    results = []
    for s in sy["syndromes"]:
        m = sum(1 for it in s["primary"] if any(satisfied(a) for a in it["alternatives"]))
        n = sum(1 for it in s["secondary"] if any(satisfied(a) for a in it["alternatives"]))

        atoms_list = [
            s["tongue"]["color"]["atoms"],
            s["tongue"]["coating"]["atoms"],
            s["pulse"]["atoms"],
        ]
        caps = [item_cap(a) for a in atoms_list]
        hits = [1 if all(x in patient for x in a) else 0 for a in atoms_list]
        sigma = sum(caps)
        t_ratio = sum(h * c for h, c in zip(hits, caps)) / sigma if sigma else 0.0
        score = 0.40 * (m / 2) + 0.35 * (n / 5) + 0.25 * t_ratio

        if m >= 2 and n >= 2:
            tier = "confirmed"
        elif m >= 2 or n >= 2:
            tier = "suspected"
        else:
            tier = "excluded"

        results.append({"id": s["id"], "name": s["name"], "m": m, "n": n,
                        "t_ratio": t_ratio, "score": score, "tier": tier})

    print(f"{'证型':<20} {'m':>2} {'s':>2} {'t_ratio':>8} {'score':>7}  档位")
    for r in sorted(results, key=lambda x: -x["score"]):
        print(f"{r['name']:<20} {r['m']:>2} {r['n']:>2} {r['t_ratio']:>8.2f} "
              f"{r['score']:>7.4f}  {r['tier']}")

    failures: list[str] = []

    target = next(r for r in results if r["id"] == "FD-02")
    if target["tier"] != "confirmed":
        failures.append(f"FD-02 应为 confirmed，实为 {target['tier']}")
    if abs(target["score"] - 0.79) > 0.005:
        failures.append(f"FD-02 得分应为 0.79，实为 {target['score']:.4f}")

    cold = next(r for r in results if r["id"] == "FD-05")
    if cold["tier"] != "suspected":
        failures.append(f"FD-05 应为 suspected（缺喜温喜按），实为 {cold['tier']}")

    damp = next(r for r in results if r["id"] == "FD-04")
    if damp["tier"] != "excluded":
        failures.append(f"FD-04 应为 excluded，实为 {damp['tier']}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  ✗", f)
        return 1

    print("\nPASS：与设计文档 4.2 节演算示例一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
