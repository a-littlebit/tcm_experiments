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

## 3. `.cache` 能不能重建：不能，至少现在不能

`.gitignore` 写「可重建」，实测结论是**功能可重建、字节不可复现**：

| 产物 | 确定性 | 依据 |
|---|---|---|
| `.cache/corpus.jsonl` | **确定** | 由 `data/prescriptions.json` 纯文本清洗而来；与 bundle 内副本 sha256 相同（`57e1724e…`） |
| `.cache/ancient_index.json` | **不确定** | 需要 bge-small 对 20,989 条语料做嵌入，取 `scores.sem` 后排 top-100 |

索引不确定的三层原因：

1. **本机缺依赖**：`.venv`（py3.13）没有 numpy/torch；`D:/workspace/env/Python/Python311`
   的 torch 是 `2.6.0+cpu`，且没装 `sentence-transformers`。
   → 当前环境直接跑 `etl/build_ancient_index.py` 会 `ModuleNotFoundError`。
2. **原产物是 GPU 算的**（脚本默认 `--device cuda`）。换 CPU 重算，同一份语料的
   `scores.sem` 会有浮点级差异，足以改变 top-100 的边界排序。
3. `source_hashes` 只校验**输入**，不保证**输出**。哈希对上只说明知识没变，
   不说明重算一次会得到同一份 JSON。

**处置：不要重建，直接用已知good的索引。**

```bash
# 从既有包里回填（这就是本次恢复做的）
cp dist/bundle-2026.11.23.1/index/ancient_index.json .cache/ancient_index.json
cp dist/bundle-2026.11.23.1/corpus/corpus.jsonl      .cache/corpus.jsonl
python etl/export_bundle.py --out dist/bundle-<version> --version <version>
```

`export_bundle.py` 里有 `_stale_reason`，会拿索引的 5 个 `source_hashes` 与当前
knowledge 比对；不一致就拒绝打包。所以「知识改了但索引没重建」不会静默产出错包。

## 4. 与 `37b305c` 的一处不同

`37b305c` 的 `export_bundle.py` 从**仓库根**的 `corpus/` / `index/` 取数，
而 builder 写的是 `.cache/`；那两个根目录从未被 git 跟踪，现在已经不存在。
本分支把 `export_bundle.py` 更新为 `feat/formula-fit-labels` 上的版本——
`SOURCES` 显式映射到 `.cache/`，并保留版本戳校验。取数语义不变，产物已逐字节验证相同。

## 5. `.cache` 里现有文件

| 文件 | 用途 |
|---|---|
| `corpus.jsonl` | 正式产物，勿删 |
| `ancient_index.json` | **已回填为 23 证型版**，勿删 |
| `ancient_index.ref23.json` | 同上，备份 |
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
