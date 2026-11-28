# 初赛发布态（release/prelim）

> 分支 `release/prelim` 停在 `37b305c`（2026-11-23 15:41），**这是产出
> `dist/bundle-2026.11.23.1` 的精确状态**：23 证型 / 102 原子 / 20,989 首语料。
>
> 国标补数据（26 证型 / 112 原子）与典籍强标注都在 `feat/formula-fit-labels` 分支上，
> 不进初赛交付。

## 1. 为什么是这个提交

`bundle-2026.11.23.1/manifest.json` 的 `producer.commit` 写的是 `37b305c`，
逐文件核对后 8 个知识文件与 `git show 37b305c:knowledge/*.json` **字节一致**
（差异只在 CRLF：仓库是 autocrlf，blob 存 LF、工作区 CRLF）。

## 2. 已产出

`dist/bundle-2026.11.29.1`：**10 个文件与 2026.11.23.1 逐个 sha256 相同**，
counts 与 producer 一致，只有 `bundle_version` / `created_at` 不同。
`validate()` 通过。

## 2b. 2026-11-29 晚：发布包去掉 ancient_index（10 → 9 文件）

`dist/bundle-2026.11.29.3`：**9 个文件**（8 份 knowledge + `corpus/corpus.jsonl`）。
9 个文件与 `2026.11.23.1` 的对应文件 sha256 完全相同，只是少了 `index/ancient_index.json`。

配套改动（`tcm_backend/inference`，commit `4700845`）：

| 项 | 变化 |
|---|---|
| 古籍映射方 | 废弃。`mapped` 恒空，只剩在线向量召回 |
| 语料位置 | `bootstrap` 复制到 `artifacts/formulas.jsonl`，在线只读产物目录 |
| 向量同源校验 | 改用 `corpus_sha256`；版本号变化不再让向量失效 |

所以现在 `export_bundle.py` 的 `SOURCES` 里没有 index，`_stale_reason`（索引版本戳校验）
也一并删除——没有索引要校验了。

## 3. `.cache` 能不能重建：能，且字节一致（已实测）

`.gitignore` 写「可重建」，2026-11-29 实测确认**成立**：

| 产物 | 确定性 | 证据 |
|---|---|---|
| `.cache/corpus.jsonl` | 确定 | 由 `data/prescriptions.json` 纯文本清洗而来；与 bundle 内副本 sha256 相同（`57e1724e…`） |
| `.cache/ancient_index.json` | **确定** | 重建产物 sha256 `d8aa54b25a9cba28`，与 `bundle-2026.11.23.1` 内副本**逐字节相同**；23/23 证型候选顺序一致，top-15 无差异 |

### 重建方式（唯一可用的 GPU 环境）

```bash
cd tcm_experiments
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  D:/workspace/env/miniconda3/envs/py310/python.exe etl/build_ancient_index.py
# 18 秒（RTX 4060），输出 .cache/ancient_index.json
```

| 项 | 值 |
|---|---|
| 解释器 | `D:/workspace/env/miniconda3/envs/py310/python.exe`（**本机唯一带 GPU torch 的环境**） |
| torch | 2.10.0+cu128，CUDA 可用 |
| sentence-transformers | 5.6.0 |
| 模型 | `BAAI/bge-small-zh-v1.5`，已在 HF 缓存（92M） |
| 必须加的两个开关 | `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`——否则 `SentenceTransformer` 联网校验会因 SSL 证书失败直接抛错 |

### 两个环境陷阱（都踩到了）

1. **项目自带 `.venv`（py3.13）跑不了**：没有 numpy / torch。
2. **`D:/workspace/env/Python/Python311` 也不行**：torch 是 `2.6.0+**cpu**`，且没装
   sentence-transformers。CPU 重算等于换了一条浮点路径，不能用来验证可复现性。

### 结论的边界

- 已验证：**同机、同环境、同 GPU** 重跑，字节一致。
- 未验证：换显卡 / 换驱动 / 换 torch 或 ST 版本。理论上 `scores.sem` 的浮点差异会改变
  top-100 的边界排序，所以跨环境重建后应当**重跑 `export_bundle` 并用 `validate` 对账**，
  不要假定一致。
- `source_hashes` 只校验**输入**（5 个源文件的哈希），不保证输出；它防的是「知识改了
  索引没重建」，不是「重建结果必相同」。

## 4. 与 `37b305c` 的一处不同

`37b305c` 的 `export_bundle.py` 从**仓库根**的 `corpus/` / `index/` 取数，
而 builder 写的是 `.cache/`；那两个根目录从未被 git 跟踪，现在已经不存在。
本分支把 `export_bundle.py` 更新为 `feat/formula-fit-labels` 上的版本——
`SOURCES` 显式映射到 `.cache/`，并保留版本戳校验。取数语义不变，产物已逐字节验证相同。

## 5. `.cache` 里现有文件

| 文件 | 用途 |
|---|---|
| `corpus.jsonl` | 正式产物，勿删 |
| `ancient_index.json` | **GPU 重建产物，与 bundle 内副本字节一致**，勿删 |
| `ancient_index.ref23.json` | 同一份的备份 |
| `ancient_index.26gb.json` | 26 证型版（国标分支用），初赛不用 |
| `fit_index.json` | 典籍强标注索引，国标分支用，初赛不用 |

## 6. 切回开发分支

```bash
git switch feat/formula-fit-labels   # 26 证型 + 典籍强标注
git switch release/prelim             # 初赛态
```

切换后 `.cache` **不会回滚**（它是 gitignored 的未跟踪文件），
所以切到国标分支后若要重建索引，得先确认 `source_hashes` 与当时的 knowledge 匹配，
否则 `export_bundle` 会拒绝。
