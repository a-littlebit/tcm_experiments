# -*- coding: utf-8 -*-
"""舌象推理：双分辨率模型（224 + 384）接入。

为什么不把训练代码搬进来：训练在独立项目 `D:/workspace/src/tongue-train`，
主仓只需要「图片 → 原子」这一步。这里只保留推理必需的部分（网络结构、
预处理、按头取用规则），权重与 cap 表通过路径引用，不复制进仓库。

用法
----
    from agent.tongue_infer import available, predict_atoms
    if available():
        hits = predict_atoms("a.jpg")          # [{atom_id, name, confidence}]

模型与 cap 的位置
----------------
默认在上级目录里找同级的 `tongue-train/out`（当前为
`D:/workspace/src/tongue-train/out`），可用环境变量 `TCM_TONGUE_DIR` 覆盖。
该目录下需有 `v17_tdx/model.pt`（四轴）、`v24_shape_only/model.pt`（舌形）、
`dual_caps.json`；舌形阈值可选 `shape_thresholds.json`。

设计要点
--------
1. 两个模型按头取用：**除苔腻走 224 外，四轴与全部舌形都走 384（v17）**。
   2026-11-18 取消了原先的"按头平均"——同数据下 224 与 384 持平，
   平均只会被弱模型拖累（每个舌形头低 9–17 pp）。见决策文档 §27.1。
2. 只解码一次：先做 384 张量，224 由它下采样得到。
3. 只输出 cap > 0 的原子——cap 来自实测指标，未达标的不输出，
   避免给下游塞 0.99 的假证据。
4. torch/PIL 惰性导入：没有 torch 的环境（只跑文本辨证）不受影响。
"""
from __future__ import annotations

import sys

import os
from functools import lru_cache
from pathlib import Path

# 子进程桥以 `python <repo>/agent/tongue_infer.py` 启动时，sys.path[0] 是 agent/，
# `from agent import ...` 会失败（cap 交集、质量门控都栽过）。这里统一补上仓库根。
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ---- 与训练端保持一致的标签顺序（顺序即 head 输出维度）----
AXES: dict[str, list[str]] = {
    "color": ["L1-T001", "L1-T002", "L1-T003", "L1-T004", "L1-T005"],
    "coat_color": ["L1-T013", "L1-T014", "L1-T015"],
    "thickness": ["L1-T016", "L1-T017"],
    "greasy": ["L1-T018", "L1-T998"],       # T998 = 非腻，阴性占位
}
BINARIES = ["L1-T007", "L1-T019", "L1-T008", "L1-T009",
            "L1-T010", "L1-T011", "L1-T012", "L1-T020"]

ATOM_NAME = {
    "L1-T001": "舌淡红", "L1-T002": "舌淡", "L1-T003": "舌红", "L1-T004": "舌绛",
    "L1-T005": "舌青紫", "L1-T006": "舌尖边红", "L1-T007": "齿痕",
    "L1-T008": "舌裂纹", "L1-T009": "瘀点", "L1-T010": "瘀斑",
    "L1-T011": "胖大舌", "L1-T012": "点刺", "L1-T013": "苔白", "L1-T014": "苔黄",
    "L1-T015": "苔灰黑", "L1-T016": "苔薄", "L1-T017": "苔厚", "L1-T018": "苔腻",
    "L1-T019": "苔剥落", "L1-T020": "苔滑",
    "L1-T021": "苔燥", "L1-T022": "地图舌",
    "L1-T998": "非腻",
}

# 三态：present 检出 / absent 评估过但未见 / not_assessed 未评估
PRESENT, ABSENT, NOT_ASSESSED = "present", "absent", "not_assessed"

# 全部舌象原子（含没有输出头的三项，它们恒为 not_assessed）
TONGUE_ATOMS: list[str] = (
    [a for ids in AXES.values() for a in ids if a != "L1-T998"]
    + list(BINARIES)
    + ["L1-T006", "L1-T021", "L1-T022"]
)


def summarize(status: dict[str, str]) -> dict[str, list[str]]:
    """把三态整理成可打印的中文名列表。"""
    out: dict[str, list[str]] = {PRESENT: [], ABSENT: [], NOT_ASSESSED: []}
    for atom, st in status.items():
        out[st].append(ATOM_NAME.get(atom, atom))
    return out


# 每个头用哪个模型。2026-11-18 复核后取消所有平均：
# 同数据下 224 与 384 基本持平（齿痕 50% vs 56%、瘀斑 40% vs 32%），
# 平均只会用弱模型的分数拖累强模型（实测每个头都下降 9-17 pp）。
# 现在只有「腻否」还依赖 224 模型——它在 384 上掉 8 个点（配对检验 p=.0011）。
# 2026-11-18：苔腻也改走 384（v17），不再单开 224 模型。
# v5 的腻否只在百度 283 张上验证过，证据强度不足以支撑一个独立模型。
AXIS_SOURCE = {"color": "384", "coat_color": "384",
               "thickness": "384", "greasy": "384"}

# 逐轴阈值。默认 0.5 对 v17 的腻否偏宽松（FPR 25%），
# 按 10% FPR 重新标定：recall 42%、acc .774（0.5 时 .717）。
AXIS_THR = {"greasy": 0.876}
BIN_SOURCE = {}          # 舌形一律用下面这个专用模型
DEFAULT_BIN = "shape"
# 舌形单独训一个模型（只回传 8 个舌形头的损失），比多任务版显著更好：
# 手机留出集 AUROC 裂纹 .883→.901、瘀斑 .768→.820（配对 bootstrap 均显著）；
# 匹配 5% FPR 后召回 瘀斑 33→40%、胖大 72→85%、剥苔 93→98%。
# 四轴仍用多任务 v17——拆开训反而略降（不显著，p=.24~1.0）。
SHAPE_MODEL = "v24_shape_only"

# 舌形头比四轴更容易过检，单独用更高的阈值。
# 实测（全阴性图「至少冒一个假舌形」的比例）：TMC 32.7%→8.8%、
# 手机批 83.2%→32.7%，阈值 0.5→0.9 换来这组改善，召回相应下降。
SHAPE_THRESHOLD = float(os.environ.get("TCM_TONGUE_SHAPE_THR", "0.9"))

# 每个舌形原子单独的标定阈值（模型分数饱和，统一阈值不可用）
SHAPE_THR_FILE = "shape_thresholds.json"

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def model_dir() -> Path:
    env = os.environ.get("TCM_TONGUE_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    # 训练项目与主仓同属 src 目录：D:/workspace/src/tongue-train/out
    for up in (3, 2):
        cand = here.parents[up] / "tongue-train" / "out"
        if cand.exists():
            return cand
    return here.parents[3] / "tongue-train" / "out"


def available() -> tuple[bool, str]:
    """返回 (可用?, 原因)。不可用时不抛异常，让调用方决定降级。"""
    d = model_dir()
    need = [d / "v17_tdx" / "model.pt", d / "dual_caps.json",
            d / SHAPE_MODEL / "model.pt"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        return False, f"缺少模型文件：{missing[0]}（可用 TCM_TONGUE_DIR 指定目录）"
    try:
        import torch  # noqa: F401
        from PIL import Image  # noqa: F401
        from torchvision import models  # noqa: F401
    except Exception as e:                                  # pragma: no cover
        return False, f"缺少依赖：{type(e).__name__}: {e}"
    return True, ""


def _build_net():
    """与训练端 `tongue-train/src/model.py::TongueNet` 结构一致。

    这里不加载 ImageNet 预训练权重：推理时会被 checkpoint 全量覆盖，
    用 `weights=None` 可以离线构建，避免首次调用去下载 98 MB。
    """
    from torch import nn
    from torchvision import models

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            bb = models.resnet50(weights=None)
            self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
            self.layer1, self.layer2 = bb.layer1, bb.layer2
            self.layer3, self.layer4 = bb.layer3, bb.layer4
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.2)
            self.axis_heads = nn.ModuleDict(
                {k: nn.Linear(2048, len(v)) for k, v in AXES.items()})
            self.bin_heads = nn.ModuleDict({a: nn.Linear(2048, 1) for a in BINARIES})

        def forward(self, x):
            h = self.stem(x)
            h = self.layer1(h)
            h = self.layer2(h)
            h = self.layer3(h)
            h = self.layer4(h)
            g = self.drop(self.pool(h).flatten(1))
            out = {f"axis:{k}": v(g) for k, v in self.axis_heads.items()}
            out.update({f"bin:{k}": v(g).squeeze(1) for k, v in self.bin_heads.items()})
            return out

    return Net()


@lru_cache(maxsize=2)
def _load(directory: str) -> tuple:
    import torch

    d = Path(directory)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(d / "model.pt", map_location=device)
    net = _build_net().to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    size = int((ck.get("cfg") or {}).get("size", 224))
    return net, size, device


@lru_cache(maxsize=1)
def _model_caps() -> dict[str, float]:
    """模型实测 cap。优先模型目录，其次训练项目里受版本管理的那份。"""
    import json

    d = model_dir()
    for p in (d / "dual_caps.json",
              d.parent / "configs" / "dual_caps.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")).get("caps", {})
    return {}


@lru_cache(maxsize=1)
def _shape_thresholds() -> dict[str, float]:
    """读标定阈值；没有就退回统一的 SHAPE_THRESHOLD。"""
    import json

    d = model_dir()
    for p in (d / SHAPE_THR_FILE, d.parent / "configs" / SHAPE_THR_FILE):
        if p.exists():
            try:
                return {k: float(v) for k, v in
                        json.loads(p.read_text(encoding="utf-8"))["thresholds"].items()}
            except Exception:
                return {}
    return {}


@lru_cache(maxsize=1)
def _kb_caps() -> dict[str, float]:
    """知识层记录的 cap —— 打分时真正生效的那一份。

    子进程桥以 `python <repo>/agent/tongue_infer.py` 启动时，sys.path[0] 是
    `agent/` 目录，`import agent.store` 会失败，交集判据被静默跳过。
    这里显式把仓库根加进去。
    """
    import sys

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from agent.store import load_knowledge

        kb = load_knowledge()
        return {a: kb.recognition_cap(a) for a in kb.symptoms}
    except Exception:
        return {}


def _usable(atom: str) -> bool:
    """两侧都得认为可用才输出。

    模型 cap 与知识层 cap 是两套：前者来自实测，后者决定打分权重。
    只按模型 cap 过滤会把知识层判为「不可及」（cap=0）的原子送进打分，
    分母为 0 会污染 t_ratio；只按知识层过滤又会丢掉模型新获得的项。
    取交集最安全，两套对齐后（跑 etl/derive_caps.py）自然放开。
    """
    mc = _model_caps()
    kc = _kb_caps()
    if mc and mc.get(atom, 0.0) <= 0:
        return False
    if kc and kc.get(atom, 0.0) <= 0:
        return False
    return True


def _to_tensor(img, size: int, device: str):
    import torch
    from torchvision import transforms

    t = transforms.functional.to_tensor(
        transforms.functional.resize(img, [size, size]))
    return t[None].to(device)


def _normalize(x):
    import torch

    mean = torch.tensor(_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def predict(image_path: str, threshold: float = 0.5,
            with_shape: bool = True,
            shape_threshold: float | None = None,
            check_quality: bool = True) -> dict:
    """单图推理。

    返回 {"atoms": [...], "status": {atom: present|absent|not_assessed},
          "probs": {...}, "sizes": (224, 384), "quality": {...}}

    先做质量门控：明显不合格的图（太小 / 找不到舌体 / 严重失焦）直接返回
    空结果 + 原因，不硬猜；轻微问题（偏色 / 偏暗 / 略糊）照常识别，
    但把告警带给调用方，由医生决定信不信。

    atoms 只含"检出"的原子，可直接喂给 `normalize.from_modalities()`；
    status 覆盖全部 22 个舌象原子，区分「看了一下，没有」与「根本没评估」。
    not_assessed 的来源有三种：模型无该输出头、cap=0、或本次未开启舌形。
    """
    q = None
    if check_quality:
        from agent import tongue_quality

        q = tongue_quality.check(image_path)
        if not q.ok:
            return {"atoms": [], "status": {a: NOT_ASSESSED for a in TONGUE_ATOMS},
                    "probs": {}, "sizes": (), "rejected": True,
                    "quality": {"level": q.level, "score": q.score,
                                "issues": q.issues, "metrics": q.metrics}}

    import torch
    from PIL import Image

    ok, why = available()
    if not ok:
        raise RuntimeError(why)

    d = model_dir()
    m384, s384, device = _load(str(d / "v17_tdx"))
    m_shape, s_shape = m384, s384
    if with_shape and DEFAULT_BIN == "shape":
        m_shape, s_shape = _load(str(d / SHAPE_MODEL))[:2]

    img = Image.open(image_path).convert("RGB")
    x_big_raw = _to_tensor(img, s384, device)
    x_big = _normalize(x_big_raw)

    x_shape = x_big
    if s_shape != s384:
        x_shape = _normalize(torch.nn.functional.interpolate(
            x_big_raw.float(), size=(s_shape, s_shape), mode="bilinear",
            antialias=True))

    with torch.no_grad():
        o384 = m384(x_big)
        o224 = o384                      # 224 模型已下线（苔腻也走 384）
        o_shape = o384 if m_shape is m384 else m_shape(x_shape)

    atoms: list[dict] = []
    probs: dict[str, dict] = {}
    # 先全部记为未评估，再逐个覆盖——保证三态互斥且不遗漏
    status: dict[str, str] = {a: NOT_ASSESSED for a in TONGUE_ATOMS}

    for ax, ids in AXES.items():
        p224 = torch.softmax(o224[f"axis:{ax}"][0], 0).cpu()
        p384 = torch.softmax(o384[f"axis:{ax}"][0], 0).cpu()
        src = AXIS_SOURCE.get(ax, "avg")
        p = p224 if src == "224" else (p384 if src == "384" else (p224 + p384) / 2)
        probs[ax] = {ATOM_NAME[a]: round(float(p[i]), 4) for i, a in enumerate(ids)}
        idx = int(p.argmax())
        atom, conf = ids[idx], float(p[idx])

        if ax == "greasy":
            # 轴是「腻 / 非腻」；非腻即"评估过、未见腻"
            target = ids[0]
            if _usable(target):
                seen = idx == 0 and conf >= AXIS_THR.get("greasy", threshold)
                status[target] = PRESENT if seen else ABSENT
                if seen:
                    atoms.append({"atom_id": target, "name": ATOM_NAME[target],
                                  "confidence": round(conf, 4)})
            continue

        # 互斥轴：argmax 为检出（且过阈值），同轴其余类为"评估过、未见"
        for i, cand in enumerate(ids):
            if not _usable(cand):
                continue
            if i == idx and conf >= threshold:
                status[cand] = PRESENT
                atoms.append({"atom_id": cand, "name": ATOM_NAME[cand],
                              "confidence": round(conf, 4)})
            else:
                status[cand] = ABSENT

    if with_shape:
        for a in BINARIES:
            if not _usable(a):
                continue                      # 无输出头/cap=0 → 保持未评估
            v224 = float(torch.sigmoid(o224[f"bin:{a}"][0]))
            v384 = float(torch.sigmoid(o_shape[f"bin:{a}"][0]))
            src = BIN_SOURCE.get(a, DEFAULT_BIN)
            v = v224 if src == "224" else (v384 if src in ("384", "shape")
                                           else (v224 + v384) / 2)
            probs[ATOM_NAME[a]] = round(v, 4)
            # 有逐原子标定值就用它；没有才退回统一阈值。
            # 早期写成 max(threshold, thr_a) 把 0.025/0.088/0.147/0.330 这
            # 四个标定值硬抬到 0.5，"5% FPR" 对它们不成立——已修正。
            thr_a = _shape_thresholds().get(a)
            if thr_a is None:
                thr_a = max(threshold, SHAPE_THRESHOLD)
            if v >= thr_a:
                status[a] = PRESENT
                atoms.append({"atom_id": a, "name": ATOM_NAME[a],
                              "confidence": round(v, 4)})
            else:
                status[a] = ABSENT

    return {"atoms": atoms, "status": status, "probs": probs,
            "sizes": (s384, s_shape), "rejected": False,
            "quality": None if q is None else {
                "level": q.level, "score": q.score,
                "issues": q.issues, "metrics": q.metrics}}


def predict_atoms(image_path: str, threshold: float = 0.5,
                  with_shape: bool = True,
                  shape_threshold: float | None = None) -> list[dict]:
    """只要原子列表，格式与 `main.py --tongue` 一致（不含 source）。"""
    return predict(image_path, threshold, with_shape, shape_threshold)["atoms"]


# --------------------------------------------------------------------------
# 跨解释器调用
# --------------------------------------------------------------------------
# 主仓跑在 uv 环境里（没装 torch），而推理需要 torch。两条路：
#   1) 当前解释器能 import torch（例如在 py310 下直接跑）→ 直接调用
#   2) 否则起一个带 torch 的子进程跑本文件，读回 JSON
# 这样主仓不用为了一个可选功能背上 2.5 GB 的 torch 依赖。

def _candidates() -> list[str]:
    out = []
    env = os.environ.get("TCM_TORCH_PYTHON")
    if env:
        out.append(env)
    out += [
        r"D:/workspace/env/miniconda3/envs/py310/python.exe",
        "python",
    ]
    return out


def _has_torch(py: str) -> bool:
    import subprocess
    try:
        r = subprocess.run([py, "-c", "import torch, torchvision"],
                           capture_output=True, timeout=90)
        return r.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def torch_python() -> str | None:
    """找一个能 import torch 的解释器。"""
    for py in _candidates():
        if Path(py).exists() and _has_torch(py):
            return py
        if py == "python" and _has_torch("python"):
            return "python"
    return None


def predict_atoms_subprocess(image_path: str, threshold: float = 0.5,
                             with_shape: bool = True,
                             full: bool = False) -> dict | list[dict]:
    """在带 torch 的解释器里跑推理，读回结果。

    full=True 时返回 {"atoms", "status"}；否则只返回原子列表。
    """
    import json
    import subprocess
    import sys

    py = torch_python()
    if not py:
        raise RuntimeError(
            "找不到带 torch 的解释器：请设置 TCM_TONGUE_DIR 指向模型目录，"
            "并用环境变量 TCM_TORCH_PYTHON 指定 python")
    cmd = [py, str(Path(__file__).resolve()), image_path,
           "--threshold", str(threshold)]
    if with_shape:
        cmd.append("--with-shape")
    if full:
        cmd.append("--full")
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"舌象推理失败：{(r.stderr or r.stdout)[-400:]}")
    if full:
        line = [l for l in r.stdout.splitlines() if l.strip().startswith('{"atoms"')]
        if not line:
            raise RuntimeError(f"舌象推理无输出：{r.stdout[-300:]}")
        return json.loads(line[-1])
    line = [l for l in r.stdout.splitlines() if l.strip().startswith("[")]
    if not line:
        raise RuntimeError(f"舌象推理无输出：{r.stdout[-300:]}")
    return json.loads(line[-1])


def infer_any(image_path: str, threshold: float = 0.5,
              with_shape: bool = True) -> list[dict]:
    """优先本进程跑；只有「缺 torch」才值得跨解释器，缺权重则直接报清楚。"""
    ok, why = available()
    if ok:
        return predict_atoms(image_path, threshold, with_shape)
    if "缺少依赖" in why or "torch" in why.lower():
        return predict_atoms_subprocess(image_path, threshold, with_shape)
    raise RuntimeError(why)


def infer_any_full(image_path: str, threshold: float = 0.5,
                   with_shape: bool = True) -> dict:
    """与 infer_any 相同，但保留三态信息。"""
    ok, why = available()
    if ok:
        return predict(image_path, threshold, with_shape)
    if "缺少依赖" in why or "torch" in why.lower():
        return predict_atoms_subprocess(image_path, threshold, with_shape,
                                        full=True)  # type: ignore[return-value]
    raise RuntimeError(why)


def _cli() -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="舌象推理（双分辨率）")
    ap.add_argument("image")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--shape-threshold", type=float,
                    default=SHAPE_THRESHOLD)
    ap.add_argument("--full", action="store_true",
                    help="输出 {atoms,status} 而不是仅原子列表")
    ap.add_argument("--with-shape", action="store_true",
                    help="同时输出舌形原子（齿痕/裂纹等）。默认关闭："
                         "舌形跨源易过检，实测在百度集图上会给出 0.99 假阳性")
    ap.add_argument("--detail", action="store_true", help="打印各轴概率")
    args = ap.parse_args()

    res = predict(args.image, args.threshold, args.with_shape,
                  args.shape_threshold)
    if args.full:
        print(json.dumps({"atoms": res["atoms"], "status": res["status"],
                          "rejected": res.get("rejected", False),
                          "quality": res.get("quality")},
                         ensure_ascii=False))
    else:
        print(json.dumps(res["atoms"], ensure_ascii=False))
    if args.detail:
        for k, v in res["probs"].items():
            if isinstance(v, dict):
                print(f"{k}: " + "  ".join(f"{n} {p:.3f}" for n, p in v.items()),
                      file=sys.stderr)
            elif v is None:
                print(f"{k}: （未训练，不输出）", file=sys.stderr)
            else:
                print(f"{k}: {v:.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(_cli())
