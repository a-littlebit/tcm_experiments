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

        # 与 diagnose._eval_tongue_pulse 同口径：空原子项跳过，可选特征缺失不计分
        atoms_list = [
            spec["atoms"]
            for spec in (s["tongue"]["color"], s["tongue"]["coating"],
                         s["tongue"].get("shape") or {}, s["pulse"])
            if spec.get("atoms")
            and not (spec.get("optional") and not any(a in patient for a in spec["atoms"]))
        ]
        caps = [item_cap(a) for a in atoms_list]
        hits = [1 if all(x in patient for x in a) else 0 for a in atoms_list]
        sigma = sum(caps)
        t_ratio = sum(h * c for h, c in zip(hits, caps)) / sigma if sigma else 0.0
        score = 0.40 * min(m / 2.0, 1.0) + 0.35 * min(n / 5.0, 1.0) + 0.25 * t_ratio

        gate = s.get("gate") or {}
        min_p = gate.get("min_primary", 2)
        min_s = gate.get("min_secondary", 2)
        if m >= min_p and n >= min_s:
            tier = "confirmed"
        elif m >= min_p or n >= min_s:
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

    # 本脚本只负责一件事：验证设计文档 4.2 节那个演算示例能被复现。
    # 曾经还断言过 S-04/S-05 的档位，但那是"只有 5 个证型"时的结论；
    # 证型集扩到 9 个后不再成立，相关断言已移除，档位正确性交给 eval/run_eval.py。
    target = next((r for r in results if r["id"] == "S-02"), None)
    if target is None:
        failures.append("未找到 S-02 脾虚气滞证")
    else:
        if target["tier"] != "confirmed":
            failures.append(f"S-02 应为 confirmed，实为 {target['tier']}")
        if abs(target["score"] - 0.79) > 0.005:
            failures.append(f"S-02 得分应为 0.79，实为 {target['score']:.4f}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  ✗", f)
        return 1

    print("\nPASS：与设计文档 4.2 节演算示例一致（S-02 confirmed, 0.79）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
