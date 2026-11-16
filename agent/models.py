"""Agent 层的唯一数据契约。

设计约束
--------
- 本文件只定义数据结构，不含任何业务逻辑、I/O、网络请求。
- `agent/` 下每个 stage 的输入输出都必须是这里定义的类型，便于单测与替换。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

SourceKind = Literal["text", "click", "tongue", "pulse"]
Tier = Literal["confirmed", "suspected", "excluded"]
FormulaKind = Literal["guideline", "ancient"]
SafetyLevel = Literal["block", "downgrade", "warn"]
SafetyAction = Literal["ok", "downgrade", "block"]


@dataclass(frozen=True)
class SymptomHit:
    """归一后的单个症状命中。

    `match` 记录证据来源方式，用于证据分级（见 docs/superpowers/specs/
    2026-11-14-symptom-atom-matching-design.md §6）：
    exact 1.00 / click 1.00 / modality 1.00 / defiller 0.90 / pattern 0.90 /
    llm 0.85 / fuzzy 0.75。低于 0.85 的不计入「确证原子」。
    """

    atom_id: str
    name: str
    source: SourceKind
    confidence: float = 1.0
    raw: str = ""
    span: tuple[int, int] | None = None
    match: str = ""

    @property
    def is_objective(self) -> bool:
        """舌象/脉象属客观证据，可信度高于自述。"""
        return self.source in ("tongue", "pulse")

    @property
    def is_confirmed(self) -> bool:
        """是否计入「确证原子」。模糊命中只是线索，不足以支撑出方。"""
        return self.confidence >= 0.85


@dataclass
class EvidenceItem:
    """证型判据中的一项，对应指南的一个编号项。"""

    kind: Literal["primary", "secondary", "tongue", "pulse"]
    no: int
    text: str
    satisfied: bool
    src: str = ""
    matched_atoms: list[str] = field(default_factory=list)
    satisfied_by: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


@dataclass
class SyndromeCandidate:
    syndrome_id: str
    name: str
    tier: Tier
    score: float
    m: int
    s: int
    t_ratio: float
    diseases: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    missing_for_confirm: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # 是否靠「被放宽的主症门槛」进的档（如胃络瘀阻 gate.min_primary=1）。
    # 这类候选在排序里要让位于达标门槛与标准一致的候选，否则会挤占追问的焦点。
    gate_relaxed: bool = False


@dataclass(frozen=True)
class CompositeHint:
    """两个证型同时成立时的提示。

    `tie=True` 表示两者得分完全持平 —— 现有证据无法区分，应该追问而不是硬选。
    `discriminators` 是「只属于其中一方、且尚未满足」的判据项：
    问这些才能把天平推向一边，问两者共有的项没有鉴别力。
    """

    primary_id: str
    primary_name: str
    secondary_id: str
    secondary_name: str
    gap: float
    tie: bool
    discriminators: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReasoningAudit:
    """对推理链的复核结论。

    `verdict=invalid` 时按降级档处理：不出方、转追问。`weakest` 必须是本次
    已识别原子之一（闭集校验），指向"若它不成立、结论就会翻转"的那一条。
    """

    verdict: Literal["valid", "weak", "invalid"]
    weakest: str = ""
    note: str = ""


@dataclass(frozen=True)
class FormulaVerdict:
    """对一首候选方的方向判定。

    `basis` 必须二选一：该证型治法的动作词，或该方功效段的原文子串。
    两者都不占，说明依据是编的（见规格 §7.1 第 4 道校验）。
    """

    name: str
    relevance: Literal["strong_match", "match", "opposite", "unrelated"]
    basis: str = ""
    syndrome_hint: str = ""
    syndrome_hint_tier: str = ""
    # basis 是否引用了证型治法里的动作词（而非功效段原文）。
    # 由 validate_judge 填写，供精选排序使用：引治法的依据比抄原文更硬。
    # 放在末尾：adjudicate_hint 用位置参数构造本类型，插在中间会错位。
    basis_from_treatment: bool = False


@dataclass(frozen=True)
class HealthAdvice:
    """一条健康建议。`basis` 是该证型治法里的动作词，程序可校验。"""

    text: str
    basis: str = ""


@dataclass(frozen=True)
class ConfirmHint:
    """一条待患者确认的证据，来自判定层的 `weakest`。

    这是**软提示**：不拦截出方、不改 `recommendations`、不动 `insufficient`，
    只把"某条上游识别结果可能被误判"显式化。`question` 同时追加到
    `followup`，供多轮会话直接读取。

    `confidence` / `match` 记录的是上游命中的方式分级（不是临床确凿度），
    只用于医生端标注，不参与任何判定。
    """

    atom: str
    question: str
    confidence: float = 0.0
    match: str = ""


@dataclass
class FormulaCandidate:
    name: str
    source_kind: FormulaKind
    evidence_level: str = ""
    strength: str = ""
    composition: list[str] = field(default_factory=list)
    modifications: list[dict] = field(default_factory=list)
    dosage: str = ""
    course: str = ""
    safety_note: str = ""
    local_source: str = ""
    local_usage: str = ""
    score: float = 0.0
    rank_reason: list[str] = field(default_factory=list)
    applicability: str = ""
    syndrome_id: str = ""
    syndrome_name: str = ""


@dataclass
class SafetyFinding:
    rule_id: str
    level: SafetyLevel
    category: str
    herb: str = ""
    reason: str = ""
    source: str = ""


@dataclass
class SafetyReport:
    action: SafetyAction
    findings: list[SafetyFinding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.action == "ok"

    @property
    def blocks(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.level == "block"]

    @property
    def downgrades(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.level == "downgrade"]


@dataclass
class FormulaRecommendation:
    """一首方 + 其安全结论，是输出层直接消费的单元。"""

    formula: FormulaCandidate
    safety: SafetyReport
    is_backup: bool = False
    disabled_reason: str = ""


@dataclass
class PatientProfile:
    """人口学与既往史。安全校验的人口学类规则依赖它。"""

    pregnant: bool = False
    lactating: bool = False
    menstruating: bool = False
    age: int | None = None
    sex: Literal["male", "female", "unknown"] = "unknown"
    conditions: list[str] = field(default_factory=list)


@dataclass
class AdviceDocument:
    patient_text: str = ""
    clinician_text: str = ""
    citations: list[str] = field(default_factory=list)
    disclaimer: str = ""
    degraded: list[str] = field(default_factory=list)


@dataclass
class AblationConfig:
    """消融开关。仅用于评测，生产路径保持默认（全部 False）。"""

    no_multimodal: bool = False   # 丢弃舌象/脉象输入，模拟多模态缺失
    no_gating: bool = False       # 排序不看档位，纯得分排序
    no_ancient: bool = False      # 不做古籍同类方检索
    strict_groups: bool = False   # 合并组只认第一个原子，模拟"不做痞满/胀满合并"
    no_insufficient_gate: bool = False  # 关掉"证据不足不出方"闸门，用于对照方向错误率


@dataclass
class DiagnosisResult:
    """一次完整推理的产出。"""

    hits: list[SymptomHit] = field(default_factory=list)
    candidates: list[SyndromeCandidate] = field(default_factory=list)
    recommendations: list[FormulaRecommendation] = field(default_factory=list)
    advice: AdviceDocument | None = None
    red_flags: list[str] = field(default_factory=list)
    halted: bool = False
    trace: list[str] = field(default_factory=list)
    # 证据不足：识别到了倾向，但证据不足以支撑出方。此时不出方，只给追问清单。
    insufficient: bool = False
    followup: list[str] = field(default_factory=list)
    # 两个及以上证型同时成立（判据重叠或真兼证）。持平者无法区分，靠 discrimination 追问。
    composites: list[CompositeHint] = field(default_factory=list)
    discrimination: list[str] = field(default_factory=list)
    # 语义召回并经判定采纳的典籍方。与 recommendations 分开存放：
    # 映射路径的候选「只增不删」，语义方被拒也不影响它们。
    semantic_formulas: list[FormulaRecommendation] = field(default_factory=list)
    # 判定结论。audit 为 None 表示未启用或判定失败，调用方据此决定是否保守处理。
    audit: ReasoningAudit | None = None
    verdicts: list[FormulaVerdict] = field(default_factory=list)
    fusion_status: str = ""
    # 证型相关的健康建议（已过治法锚定与药名检查）。为空时 compose 回退模板条款。
    health_advice: list[HealthAdvice] = field(default_factory=list)
    # 判定层 weakest 指向的待确认证据。软提示，不影响出方。
    confirm_hints: list[ConfirmHint] = field(default_factory=list)

    @property
    def confirmed(self) -> list[SyndromeCandidate]:
        return [c for c in self.candidates if c.tier == "confirmed"]

    @property
    def suspected(self) -> list[SyndromeCandidate]:
        return [c for c in self.candidates if c.tier == "suspected"]

    @property
    def top(self) -> SyndromeCandidate | None:
        ranked = [c for c in self.candidates if c.tier != "excluded"]
        return ranked[0] if ranked else None
