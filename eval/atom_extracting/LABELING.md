# Atom labeling report

- 标注者：AI assistant using Copilot SDK in VS Code（模型名未在会话中提供）
- 日期：2026-11-15
- 输入：`q_a.jsonl` 120 行，`q_b.jsonl` 120 行，共 240 行。任务描述写明 238 行，但源文件实际各为 120 行；未擅自删除任何源记录。
- 所用 prompt 要点：只依据 `text` 标注明确症状；否定内容不标；按字面处理歧义并记录；原子按 ID 排序去重；OOV 记录原子体系未覆盖的不适；严格按 `syndromes.json` 的 primary/secondary、groups 和 gate 机械计算 `m/s/syndrome`；按文本 SHA-256 确定 split。

## SHA-256

| 文件 | SHA-256 |
|---|---|
| `q_a.jsonl` | `E39BB9D339344B6CE572D9645846BCC73B1F77E643E9CDAF675AA13ECC04BC93` |
| `q_b.jsonl` | `267F7844F76C2A3B5DE2265E1EFD693351F327F6E4BB8DF3F3CA72D04E494A82` |
| `labeled_a.jsonl` | `8FAC44EC0BD044CA1A1717329C4801B21D1039FC81AF7DD0F2D085578B59F907` |
| `labeled_b.jsonl` | `0D4E5CD73B47F65B80ED0184D16451D3B1A3E05D978F8B65FBF99D64556B9412` |
| `labeled_all.jsonl` | `CFD80B7B3620B253BEC0B743E92C24F993E3525186D61F1146CE4A2411F17DA8` |

## 自检结果

执行：`python eval\atom_extracting\verify_labels.py`

- JSONL 解析：通过
- 源文本逐字一致：通过
- ID 唯一：通过
- 原子 ID 均存在于 `l1_symptoms.json`：通过
- SHA-256 split：通过
- `m/s/syndrome/syndrome_alt` 机械重算：0 处不一致
- 行数：240
- split：dev 131，holdout 109
- kind：pos 200，neg 40
- atoms 总数：397
- ambiguous：0
- OOV 条目数：4
- 被标 0 次的原子：`L1-P001`、`L1-P002`、`L1-P003`、`L1-P004`、`L1-S004`、`L1-S009`、`L1-S053`、`L1-S065`、`L1-S067`、`L1-T001`–`L1-T022`

原子计数：

```text
L1-S001:21 L1-S002:1 L1-S003:8 L1-S005:6 L1-S006:15 L1-S007:8
L1-S008:14 L1-S010:8 L1-S011:3 L1-S012:1 L1-S013:3 L1-S014:6
L1-S015:2 L1-S016:6 L1-S017:16 L1-S018:2 L1-S019:7 L1-S020:7
L1-S021:11 L1-S022:13 L1-S023:4 L1-S024:15 L1-S025:12 L1-S026:10
L1-S027:3 L1-S028:4 L1-S029:20 L1-S030:1 L1-S031:1 L1-S032:11
L1-S033:4 L1-S034:1 L1-S035:2 L1-S036:4 L1-S037:5 L1-S038:4
L1-S039:1 L1-S040:4 L1-S041:2 L1-S042:2 L1-S043:3 L1-S044:7
L1-S045:15 L1-S046:2 L1-S047:8 L1-S048:4 L1-S049:12 L1-S050:10
L1-S051:3 L1-S052:6 L1-S054:2 L1-S055:3 L1-S056:3 L1-S057:3
L1-S058:12 L1-S059:3 L1-S060:1 L1-S061:1 L1-S062:12 L1-S063:6
L1-S064:2 L1-S066:2 L1-S068:7 L1-S069:2
```

### 随机复标

使用固定随机种子 `20261115` 抽取 10 条，仅看 `text` 独立复标。10/10 条与首次 atoms/kind 一致；不一致用例：无。抽样 ID：A-G078、A-G007、B-G002、B-G060、B-G077、B-G064、B-G050、B-G093、B-G035、A-G042。

## 规范之外的统一判断

- “胃里堵/塞/顶住”按胃脘痞满（`L1-S001`）处理；明确“胃胀”按 `L1-S002`，明确腹部鼓胀按 `L1-S068`。
- “饭后/吃完更明显”才加餐后加重（`L1-S029`）；松裤腰本身不额外推出腹胀。
- “拉稀/腹泻”按泄泻（`L1-S047`），“不成形/便溏”按便溏（`L1-S014`）；干稀交替按 `L1-S055`。
- “胸口火辣/烧”按烧心（`L1-S032`）；明确胸骨后/胸口后灼热另标 `L1-S033`。
- 同一文本出现“以前……现在……”的病史对比，仅在明确表达两种排便状态时标交替（`L1-S055`）。

## 留出集隔离声明

标注过程中**没有读过系统实现，也没有跑过系统预测**。没有读取 `eval/colloquial_cases.jsonl`、`eval/COLLOQUIAL_CHANGELOG.md`、`knowledge/colloquial_expansions.json`、`knowledge/symptom_patterns.json`、设计文档或被禁止执行的实现/评测文件；仅读取了任务允许的标签空间、证型判据和两份输入。
