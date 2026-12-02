# 线上实现的只读快照

这里的文件是**从正式项目抄过来的代码快照**，不是依赖。实验仓不 import
推理仓的任何模块，正式项目怎么改都不会让这里的实验跑不起来（反之亦然）。

| 文件 | 抄自 |
|---|---|
| `shortlist.py` | `tcm_inference_backend:src/tcm_inference/text/shortlist.py` |
| `recall.py` | `tcm_inference_backend:src/tcm_agent/tools/recall.py`（只取纯排序部分） |
| `onnx_embed.py` | `tcm_inference_backend:src/tcm_inference/retrieval/onnx_embed.py` |
| `snapshot.py` | 复刻 `src/tcm_inference/graph/memory.py` 的 `atoms()` 数据形状 |
| `followup_shared.py` | `tcm_inference_backend:src/tcm_inference/steps/followup.py`（commit `00efe50`，改造前的对照） |
| `followup_need.py` | `tcm_inference_backend:src/tcm_inference/steps/followup.py`（commit `78e5d3b`，按 need 排序 + 目标集内稀缺度 + 否认/撤回过滤） |

- **快照源 commit**：召回四件为 `ee0ca18`（2026-12-01）；两个追问策略分别为
  `00efe50` 与 `78e5d3b`（2026-12-02）。
- **改动范围**：只把 `KnowledgeRepository` / `Embedder` 的类型注解换成 `Any`，
  删掉对仓储各方法的调用以外的 import。**算法与常量逐行未改。**
- **为什么抄而不是引用**：正式项目按自己的节奏迭代，实验要能独立复现。
  引用上游等于「上游一改，历史数字全部不可解释」。

## 什么时候要重新同步

正式项目改了以下任一内容，就需要重新抄一遍并在表里更新 commit：

- `shortlist.py` 的 `K_CLAUSE` / `K_SENT` / `K_LEX` 或三路构造方式
- `recall.py` 的排序公式 `0.4*名称档 + 0.2*语义 + 0.15*BM25` 或 `top_k` 默认值
- `onnx_embed.py` 的 pooling / 归一化口径

**例外**：`followup_shared.py` 与 `followup_need.py` 是追问实验的**对照双方**，
按设计冻结，不随正式项目更新。要比较「新策略 vs 更新的策略」时，另建快照文件。

同步后要**重跑一遍本目录的历史实验数字**，并在实验报告里注明「数字对应快照 X」。
否则「同一个实验两次跑出不同结果」会无法归因。
