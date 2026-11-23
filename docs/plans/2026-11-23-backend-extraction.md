# tcm_backend 抽取重构实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 把原型的主干流程抽成 `tcm_backend/inference`（CPU 服务）与 `tcm_backend/tongue`（GPU/本地推理）两个独立仓库，运行期只依赖 Neo4j 与发布包。

**Architecture:** 原型新增 `export_bundle.py` 产出带 manifest 的发布包；inference 用 `bootstrap` 完成导图与建向量；在线推理由 `InferenceState` + 六个步骤函数组成，证据变更触发下游失效；LangChain 只承担 LLM、Embedding、向量库与结构化输出。

**Tech Stack:** Python 3.12 + uv、pydantic v2、pydantic-settings、neo4j 6.x、langchain-core/langchain-openai、onnxruntime、numpy、pytest；tongue 复用 py310 + torch。

**设计文档:** `docs/superpowers/specs/2026-11-23-backend-extraction-design.md`

---

## 0. 前置约定

- 原型仓库改动走分支 `feat/export-bundle`，其余在 `master`。
- 两个新仓库：`D:/workspace/src/tcm_backend/inference`、`D:/workspace/src/tcm_backend/tongue`，各自 `git init`。
- 所有命令在各自仓库根目录执行；Windows 下用 `bash`（Git Bash）。
- 每个 Task 结束必须提交；提交信息按任务给的字面量。

---

## Phase 0 · 原型：发布包

### Task 1: export_bundle 脚本

**Files:**
- Create: `D:/workspace/src/tcm/etl/export_bundle.py`
- Test: `D:/workspace/src/tcm/tests/test_export_bundle.py`

**Step 1: 写失败测试**

```python
import json, hashlib
from pathlib import Path
import pytest
from etl.export_bundle import export

def _fake_tree(tmp: Path):
    (tmp/"knowledge").mkdir()
    (tmp/"corpus").mkdir()
    (tmp/"index").mkdir()
    (tmp/"knowledge"/"l1_symptoms.json").write_text('{"symptoms":[]}', encoding="utf-8")
    (tmp/"knowledge"/"syndromes.json").write_text('{"syndromes":[]}', encoding="utf-8")
    (tmp/"knowledge"/"herb_properties.json").write_text('{}', encoding="utf-8")
    (tmp/"knowledge"/"safety_rules.json").write_text('{}', encoding="utf-8")
    (tmp/"knowledge"/"colloquial_expansions.json").write_text('{"atoms":{}}', encoding="utf-8")
    (tmp/"knowledge"/"symptom_patterns.json").write_text('{"patterns":[]}', encoding="utf-8")
    (tmp/"knowledge"/"syndrome_function_map.json").write_text('{}', encoding="utf-8")
    (tmp/"knowledge"/"treatment_lexemes.json").write_text('{}', encoding="utf-8")
    (tmp/"corpus"/"corpus.jsonl").write_text('{"id":1}\n', encoding="utf-8")
    (tmp/"index"/"ancient_index.json").write_text('{"syndromes":{}}', encoding="utf-8")

def test_manifest_covers_every_file(tmp_path):
    src, out = tmp_path/"src", tmp_path/"out"
    _fake_tree(src)
    export(src, out)
    m = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    listed = {f["path"] for f in m["files"]}
    actual = {str(p.relative_to(out)).replace("\\", "/")
              for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"}
    assert listed == actual
    for f in m["files"]:
        data = (out/f["path"]).read_bytes()
        assert f["sha256"] == hashlib.sha256(data).hexdigest()
        assert f["bytes"] == len(data)

def test_tampered_file_is_detected(tmp_path):
    src, out = tmp_path/"src", tmp_path/"out"
    _fake_tree(src); export(src, out)
    p = out/"corpus"/"corpus.jsonl"
    p.write_text('{"id":2}\n', encoding="utf-8")
    from etl.export_bundle import validate
    with pytest.raises(ValueError, match="sha256"):
        validate(out)
```

**Step 2: 运行，确认失败**

Run: `uv run --with pytest pytest tests/test_export_bundle.py -q`
Expected: FAIL（`ModuleNotFoundError: etl.export_bundle`）

**Step 3: 实现**

```python
# etl/export_bundle.py
from __future__ import annotations
import hashlib, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "knowledge/l1_symptoms.json", "knowledge/syndromes.json",
    "knowledge/herb_properties.json", "knowledge/safety_rules.json",
    "knowledge/colloquial_expansions.json", "knowledge/symptom_patterns.json",
    "knowledge/syndrome_function_map.json", "knowledge/treatment_lexemes.json",
    "corpus/corpus.jsonl", "index/ancient_index.json",
]
SCHEMA = "tcm_bundle.v1"

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _stale_reason(root: Path) -> str | None:
    """索引版本戳必须与当前知识/语料一致，否则拒绝打包。"""
    idx = json.loads((root/"index"/"ancient_index.json").read_text(encoding="utf-8"))
    stamps = idx.get("source_hashes") or {}
    for key, rel in (("l1_symptoms", "knowledge/l1_symptoms.json"),
                     ("syndromes", "knowledge/syndromes.json"),
                     ("corpus", "corpus/corpus.jsonl")):
        want = stamps.get(key)
        got = _sha(root/rel)[:16]
        if want and want != got:
            return f"{rel} 与索引版本戳不一致（索引 {want} / 当前 {got}），请重跑 build_ancient_index.py"
    return None

def export(root: Path, out: Path, version: str | None = None) -> dict:
    root, out = Path(root), Path(out)
    reason = _stale_reason(root)
    if reason:
        raise SystemExit(reason)
    missing = [r for r in REQUIRED if not (root/r).exists()]
    if missing:
        raise SystemExit(f"缺少文件：{missing}")
    tmp = out.with_suffix(".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    files = []
    for rel in REQUIRED:
        dst = tmp/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/rel, dst)
        files.append({"path": rel, "bytes": dst.stat().st_size, "sha256": _sha(dst)})
    manifest = {
        "schema_version": SCHEMA,
        "bundle_version": version or datetime.now().strftime("%Y.%m.%d.1"),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "producer": {"project": "tcm", "commit": _git_head(root), "python": sys.version.split()[0]},
        "counts": _counts(tmp),
        "recommended_embedding": {"model": "BAAI/bge-small-zh-v1.5", "dim": 512, "normalize": True},
        "files": files,
    }
    (tmp/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return manifest

def validate(bundle: Path) -> dict:
    m = json.loads((Path(bundle)/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version") != SCHEMA:
        raise ValueError(f"schema_version 不支持：{m.get('schema_version')}")
    for f in m["files"]:
        p = Path(bundle)/f["path"]
        if _sha(p) != f["sha256"]:
            raise ValueError(f"sha256 不匹配：{f['path']}")
        if p.stat().st_size != f["bytes"]:
            raise ValueError(f"bytes 不匹配：{f['path']}")
    return m

def _counts(root: Path) -> dict:
    l1 = json.loads((root/"knowledge"/"l1_symptoms.json").read_text(encoding="utf-8"))
    syn = json.loads((root/"knowledge"/"syndromes.json").read_text(encoding="utf-8"))
    corpus = sum(1 for _ in (root/"corpus"/"corpus.jsonl").open(encoding="utf-8"))
    return {"atoms": len(l1.get("symptoms") or []),
            "syndromes": len(syn.get("syndromes") or []), "corpus_docs": corpus}

def _git_head(root: Path) -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                        cwd=root, text=True).strip()
    except Exception:
        return "unknown"

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--version")
    a = ap.parse_args()
    m = export(Path(a.root), Path(a.out), a.version)
    print(f"已导出 {m['bundle_version']}：{len(m['files'])} 个文件，counts={m['counts']}")
```

**Step 4: 运行，确认通过**

Run: `uv run --with pytest pytest tests/test_export_bundle.py -q`
Expected: `2 passed`

**Step 5: 提交**

```bash
git checkout -b feat/export-bundle
git add etl/export_bundle.py tests/test_export_bundle.py
git commit -m "feat(etl): export_bundle 产出带 manifest 的发布包

- 先校验 ancient_index 版本戳，拒绝半新半旧的包
- manifest 覆盖每个文件（sha256+bytes），原子写入"
```

---

### Task 2: 生成基线发布包

**Files:**
- Create: `D:/workspace/src/tcm/dist/bundle-2026.11.23.1/`（不入 git，`dist/` 加进 `.gitignore`）

**Step 1: 确认 `.gitignore`**

原型的 `.gitignore` 已含 `dist/`，无需改动；若被删过，补回这一行。

**Step 2: 生成**

Run: `uv run python etl/export_bundle.py --out dist/bundle-2026.11.23.1 --version 2026.11.23.1`
Expected: `已导出 2026.11.23.1：10 个文件，counts={...}`

**Step 3: 校验一次**

Run: `uv run python -c "from etl.export_bundle import validate; from pathlib import Path; m=validate(Path('dist/bundle-2026.11.23.1')); print(m['bundle_version'], len(m['files']))"`
Expected: `2026.11.23.1 10`

**Step 4: 无需提交**（发布包是产物，不入库）

---

## Phase 1 · inference 骨架

### Task 3: 仓库初始化

**Files:**
- Create: `D:/workspace/src/tcm_backend/inference/pyproject.toml`
- Create: `.env.example`、`.gitignore`、`README.md`

**Step 1: 建目录与仓库**

```bash
mkdir -p /d/workspace/src/tcm_backend/inference
cd /d/workspace/src/tcm_backend/inference && git init -b main
mkdir -p src/tcm_inference/{domain,graph,text,retrieval,steps,llm} tests etl contracts
```

**Step 2: 写 `pyproject.toml`**

```toml
[project]
name = "tcm-inference"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "pydantic>=2.7", "pydantic-settings>=2.3",
  "neo4j>=6.4", "numpy>=2.0",
  "langchain-core>=1.0", "langchain-openai>=1.0",
  "onnxruntime>=1.20", "tokenizers>=0.20",
]
[project.optional-dependencies]
dev = ["pytest>=8", "jsonschema>=4"]
[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

**Step 3: 写 `.env.example` 与 `.gitignore`**

```
TCM_NEO4J_URI=bolt://localhost:7687
TCM_NEO4J_USER=neo4j
TCM_NEO4J_PASSWORD=change-me
TCM_NEO4J_DATABASE=neo4j
TCM_EMBED_BACKEND=onnx
TCM_EMBED_MODEL=BAAI/bge-small-zh-v1.5
TCM_EMBED_ONNX_PATH=./artifacts/bge-small-zh-v1.5.onnx
TCM_LLM_MODEL=kimi-k3.1-pro
TCM_LLM_BASE_URL=https://maas.qianwenaiapi.com/compatible-mode/v1
TCM_LLM_API_KEY_ENV=DASHSCOPE_API_KEY
TCM_ARTIFACT_DIR=./artifacts
TCM_BUNDLE_DIR=./bundle
```

`.gitignore`：`.venv/`、`__pycache__/`、`.env`、`bundle/`、`artifacts/`、`.pytest_cache/`

**Step 4: 安装并验证**

Run: `uv sync --extra dev && uv run python -c "import pydantic, neo4j, langchain_core; print('ok')"`
Expected: `ok`

**Step 5: 提交**

```bash
git add -A && git commit -m "chore: inference 仓库骨架（py3.12 + uv）"
```

---

### Task 4: domain 模型

**Files:**
- Create: `src/tcm_inference/domain/__init__.py`、`evidence.py`、`state.py`、`result.py`
- Test: `tests/test_state.py`

**Step 1: 写失败测试**

```python
from tcm_inference.domain.state import InferenceState, Stage
from tcm_inference.domain.evidence import Evidence

def test_evidence_change_resets_downstream():
    s = InferenceState.new("s1")
    s = s.with_evidence(Evidence(atom_id="L1-S001", source="text", confidence=1.0))
    s = s.model_copy(update={"stage": Stage.FORMULATED, "formulas": object()})
    s2 = s.with_evidence(Evidence(atom_id="L1-T002", source="doctor", confidence=1.0))
    assert s2.stage == Stage.NORMALIZED
    assert s2.formulas is None and s2.diagnosis is None
    assert s2.audit[-1].reason == "evidence_change"
```

**Step 2: 运行，确认失败**

Run: `uv run pytest tests/test_state.py -q`
Expected: FAIL（模块不存在）

**Step 3: 实现**

```python
# domain/evidence.py
from typing import Literal
from pydantic import BaseModel, Field

Source = Literal["text", "click", "tongue_model", "pulse_device", "doctor"]

class Evidence(BaseModel):
    atom_id: str
    source: Source
    confidence: float = Field(ge=0, le=1)
    raw: str | None = None
    model_version: str | None = None
    corrected_from: str | None = None
```

```python
# domain/state.py
from __future__ import annotations
from enum import StrEnum
from pydantic import BaseModel, Field
from .evidence import Evidence

class Stage(StrEnum):
    CREATED = "created"; NORMALIZED = "normalized"; DIAGNOSED = "diagnosed"
    AWAITING_FOLLOWUP = "awaiting_followup"; FORMULATED = "formulated"
    COMPLETED = "completed"; HALTED = "halted"

class AuditEvent(BaseModel):
    step: str; reason: str; detail: str | None = None

class InferenceState(BaseModel):
    session_id: str
    case_id: str | None = None
    schema_version: str = "state.v1"
    knowledge_version: str = ""
    stage: Stage = Stage.CREATED
    text: str = ""
    clicked: list[str] = []
    evidence: dict[str, Evidence] = {}
    diagnosis: object | None = None
    followup: object | None = None
    formulas: object | None = None
    ancient: object | None = None
    audit: list[AuditEvent] = []

    @classmethod
    def new(cls, session_id: str) -> "InferenceState":
        return cls(session_id=session_id)

    def with_evidence(self, e: Evidence) -> "InferenceState":
        ev = dict(self.evidence); ev[e.atom_id] = e
        return self.model_copy(update={
            "evidence": ev, "stage": Stage.NORMALIZED,
            "diagnosis": None, "followup": None, "formulas": None, "ancient": None,
            "audit": self.audit + [AuditEvent(step="ingest", reason="evidence_change",
                                              detail=e.atom_id)],
        })
```

**Step 4: 跑通**

Run: `uv run pytest tests/test_state.py -q`
Expected: `1 passed`

**Step 5: 提交**

```bash
git add src/tcm_inference/domain tests/test_state.py
git commit -m "feat(domain): Evidence/InferenceState 与证据变更失效规则"
```

---

### Task 5: config 与 bundle 校验

**Files:**
- Create: `src/tcm_inference/config.py`、`src/tcm_inference/bundle.py`
- Test: `tests/test_bundle.py`

**Step 1: 写失败测试**

```python
import json, hashlib
from pathlib import Path
import pytest
from tcm_inference.bundle import load_bundle

def _bundle(tmp: Path):
    (tmp/"knowledge").mkdir(); (tmp/"corpus").mkdir(); (tmp/"index").mkdir()
    for rel, body in [("knowledge/l1_symptoms.json", "{}"), ("corpus/corpus.jsonl", "{}\n"),
                      ("index/ancient_index.json", "{}")]:
        (tmp/rel).write_text(body, encoding="utf-8")
    files = [{"path": r, "bytes": (tmp/r).stat().st_size,
              "sha256": hashlib.sha256((tmp/r).read_bytes()).hexdigest()}
             for r in ("knowledge/l1_symptoms.json", "corpus/corpus.jsonl", "index/ancient_index.json")]
    (tmp/"manifest.json").write_text(json.dumps({
        "schema_version": "tcm_bundle.v1", "bundle_version": "2026.11.23.1",
        "counts": {"atoms": 1}, "files": files}), encoding="utf-8")

def test_load_ok(tmp_path):
    _bundle(tmp_path); b = load_bundle(tmp_path)
    assert b.version == "2026.11.23.1"

def test_tamper_rejected(tmp_path):
    _bundle(tmp_path)
    (tmp_path/"corpus/corpus.jsonl").write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_bundle(tmp_path)
```

**Step 2: 运行，确认失败**

Run: `uv run pytest tests/test_bundle.py -q` → FAIL

**Step 3: 实现**

```python
# config.py
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TCM_", env_file=".env", extra="ignore")
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    embed_backend: str = "onnx"
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_onnx_path: str = "./artifacts/bge-small-zh-v1.5.onnx"
    llm_model: str = "kimi-k3.1-pro"
    llm_base_url: str = ""
    llm_api_key_env: str = "DASHSCOPE_API_KEY"
    artifact_dir: str = "./artifacts"
    bundle_dir: str = "./bundle"
```

```python
# bundle.py
import hashlib, json
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {"tcm_bundle.v1"}
REQUIRED = {
    "knowledge/l1_symptoms.json", "knowledge/syndromes.json",
    "knowledge/herb_properties.json", "knowledge/safety_rules.json",
    "knowledge/colloquial_expansions.json", "knowledge/symptom_patterns.json",
    "knowledge/syndrome_function_map.json", "knowledge/treatment_lexemes.json",
    "corpus/corpus.jsonl", "index/ancient_index.json",
}

@dataclass(frozen=True)
class Bundle:
    root: Path; version: str; schema: str; counts: dict; manifest: dict

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def load_bundle(root: Path) -> Bundle:
    root = Path(root)
    m = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version") not in SUPPORTED:
        raise ValueError(f"不支持的 schema_version: {m.get('schema_version')}")
    listed = {f["path"] for f in m["files"]}
    if missing := REQUIRED - listed:
        raise ValueError(f"manifest 缺少必需文件: {sorted(missing)}")
    for f in m["files"]:
        p = root/f["path"]
        if _sha(p) != f["sha256"]:
            raise ValueError(f"sha256 不匹配: {f['path']}")
    return Bundle(root, m["bundle_version"], m["schema_version"], m.get("counts") or {}, m)
```

**Step 4: 跑通并提交**

Run: `uv run pytest tests/test_bundle.py -q` → `2 passed`

```bash
git add src/tcm_inference/config.py src/tcm_inference/bundle.py tests/test_bundle.py
git commit -m "feat: Settings 与发布包校验（manifest/哈希）"
```

---

## Phase 2 · 图谱

### Task 6: import_graph 与 verify

**Files:**
- Create: `etl/import_graph.py`、`etl/verify.py`
- Test: `tests/test_import_graph.py`（无 Neo4j 时 skip）

**Step 1: 写测试（用环境变量守卫）**

```python
import os, pytest
pytestmark = pytest.mark.skipif(not os.getenv("TCM_NEO4J_PASSWORD"), reason="需要 Neo4j")

def test_import_and_counts():
    from etl.import_graph import import_bundle
    from tcm_inference.config import Settings
    from tcm_inference.bundle import load_bundle
    from pathlib import Path
    s = Settings()
    b = load_bundle(Path(s.bundle_dir))
    got = import_bundle(b, s)
    assert got["atoms"] == b.counts["atoms"]
    assert got["syndromes"] == b.counts["syndromes"]
```

**Step 2: 运行，确认失败**

Run: `uv run pytest tests/test_import_graph.py -q`
Expected: SKIPPED 或 FAIL（模块不存在）

**Step 3: 实现要点**

- 把原型 `graph/export_snapshot.py` 复制为 `etl/snapshot.py`，把固定的 `ROOT/knowledge` 改为 `bundle.root/knowledge`（唯一改动点）
- 六份 Meta：`l1`、`syndromes`、`safety`、`herbs`、`expansions`、`patterns`，payload 为原始 JSON 字符串
- 额外写 `TCM_Meta(key="bundle_version", payload="{\"version\": \"...\"}")`
- 批量 `UNWIND $rows`，每 500 条一批；导入前 `MATCH (m:TCM_Meta {key:'bundle_version'})` 判断是否同版本，同版本直接返回
- `verify.py`：`counts` 对账 + 一条样例查询（`MATCH (s:Syndrome)-[:RECOMMENDS]->(f:Formula) RETURN ... LIMIT 1`）

**Step 4: 本地跑一次（有 Neo4j 时）**

Run:
```bash
export TCM_BUNDLE_DIR=/d/workspace/src/tcm/dist/bundle-2026.11.23.1
uv run python -m etl.import_graph && uv run python -m etl.verify
```
Expected: `atoms=102 syndromes=23 ... verify ok`

**Step 5: 提交**

```bash
git add etl/import_graph.py etl/verify.py tests/test_import_graph.py
git commit -m "feat(etl): 发布包导入 Neo4j 与对账校验"
```

---

### Task 7: Repository 协议与 Neo4j 实现

**Files:**
- Create: `src/tcm_inference/graph/repository.py`、`neo4j_repo.py`
- Test: `tests/test_repository_fake.py`（Fake 实现单测，不需要 Neo4j）

**Step 1: 写协议与 Fake 测试**

```python
from tcm_inference.graph.repository import KnowledgeRepository

def test_fake_repo_satisfies_protocol(fake_repo):
    assert isinstance(fake_repo, KnowledgeRepository)
    assert fake_repo.atom("L1-S001")["name"] == "胃脘痞满"
    assert fake_repo.syndromes()[0]["id"].startswith("S-")
```

**Step 2: 运行，确认失败**

Run: `uv run pytest tests/test_repository_fake.py -q` → FAIL

**Step 3: 实现**

```python
# graph/repository.py
from typing import Protocol, Any

class KnowledgeRepository(Protocol):
    def meta(self, key: str) -> dict: ...
    def atoms(self) -> dict[str, dict]: ...
    def syndromes(self) -> list[dict]: ...
    def formulas_for(self, syndrome_id: str) -> list[dict]: ...
    def resolve_herb(self, name: str) -> str | None: ...
    def bundle_version(self) -> str: ...
```

Neo4j 实现：启动时一次 `MATCH (m:TCM_Meta)` 取六份 payload，构造内存索引（等价原型 `Knowledge.term_index`）；`resolve_herb` 按需 Cypher（13k 别名不预载）。

**Step 4: 跑通并提交**

Run: `uv run pytest tests/test_repository_fake.py -q` → PASS

```bash
git add src/tcm_inference/graph tests/test_repository_fake.py
git commit -m "feat(graph): KnowledgeRepository 协议与 Neo4j 实现"
```

---

## Phase 3 · 核心推理

### Task 8: 文本匹配（四层 + 否定）

**Files:**
- Create: `src/tcm_inference/text/matcher.py`
- Test: `tests/test_matcher.py`（从原型 `tests/test_normalize_text.py` 挑 12 条）

**Step 1: 迁测试并跑失败**

把原型 `tests/test_normalize_text.py` 中与否定/虚词/模糊相关的用例复制到新文件，改 import 为 `from tcm_inference.text.matcher import from_text`。

Run: `uv run pytest tests/test_matcher.py -q` → FAIL

**Step 2: 实现**

复制原型 `agent/normalize.py` 的 `from_text` 及其私有函数；删除 `from_clicks/from_modalities/merge`（这些进 steps/evidence）。依赖从 `Knowledge` 改为 `KnowledgeRepository`（只用 `term_index` 与 `pattern_index`）。

**Step 3: 跑通**

Run: `uv run pytest tests/test_matcher.py -q` → 全部 PASS

**Step 4: 提交**

```bash
git add src/tcm_inference/text/matcher.py tests/test_matcher.py
git commit -m "feat(text): 四层文本匹配与否定处理"
```

---

### Task 9: 短清单（BM25 + 语义接口）

**Files:**
- Create: `src/tcm_inference/text/shortlist.py`
- Test: `tests/test_shortlist.py`

**Step 1: 写失败测试**

```python
def test_bm25_hits_colloquial(fake_repo):
    from tcm_inference.text.shortlist import lex_rank
    assert lex_rank("胃里堵得慌", fake_repo, k=1) == ["胃脘痞满"]

def test_union_includes_modifiers(fake_repo):
    from tcm_inference.text.shortlist import build
    names = build("遇冷加重", fake_repo, embedder=None)
    assert "遇冷加重" in names
```

**Step 2: 运行失败 → 实现**

复制原型 `agent/atom_shortlist.py` 的 `_char_terms/_BM25/lex_rank/_segments/_bigrams` 与 `build`；`_vectors/_encoder` 改为接受注入的 `Embedder` 协议（Task 12 实现真身，测试用 `FakeEmbedder` 返回固定向量）；无 embedder 时只走字面 + 修饰常驻。

**Step 3: 跑通**

Run: `uv run pytest tests/test_shortlist.py -q` → PASS

**Step 4: 提交**

```bash
git add src/tcm_inference/text/shortlist.py tests/test_shortlist.py
git commit -m "feat(text): 短清单（BM25 + 可注入语义通路）"
```

---

### Task 10: 辨证与安全

**Files:**
- Create: `src/tcm_inference/steps/diagnose.py`、`src/tcm_inference/safety.py`
- Test: `tests/test_diagnose.py`、`tests/test_safety.py`

**Step 1: 迁测试**

复制原型 `tests/test_diagnose_tier.py` 的档位/复合证用例与 `tests/test_agent.py` 里安全相关用例；import 改为新模块；构造 `FakeRepository` 返回同样的证型数据。

**Step 2: 运行失败**

Run: `uv run pytest tests/test_diagnose.py tests/test_safety.py -q` → FAIL

**Step 3: 实现**

- `diagnose.py`：复制 `agent/diagnose.py` 的 `score/tier/_eval_tongue_pulse`；输入改为 `evidence: dict[str, Evidence]` + repository；返回 `DiagnosisSnapshot`
- `safety.py`：复制 `agent/safety.py` 的 `check_formula/check_red_flags`，依赖 repository 的 herbs/safety

**Step 4: 跑通**

Run: `uv run pytest tests/test_diagnose.py tests/test_safety.py -q` → PASS

**Step 5: 提交**

```bash
git add src/tcm_inference/steps/diagnose.py src/tcm_inference/safety.py tests/test_diagnose.py tests/test_safety.py
git commit -m "feat(steps): 档位辨证与安全校验"
```

---

### Task 11: 六个步骤与失效联动

**Files:**
- Create: `src/tcm_inference/steps/base.py`、`ingest.py`、`normalize.py`、`followup.py`、`formulas.py`、`ancient.py`
- Test: `tests/test_steps_flow.py`

**Step 1: 写流程测试**

```python
def test_evidence_change_invalidates_formulas(fake_deps):
    from tcm_inference.steps import ingest, diagnose, formulas
    s = ingest.text(InferenceState.new("s"), "胃脘隐痛喜温喜按", fake_deps)
    s = diagnose.run(s, fake_deps)
    s = formulas.run(s, fake_deps)
    assert s.stage == Stage.FORMULATED
    s = ingest.evidence(s, Evidence(atom_id="L1-T002", source="doctor", confidence=1.0), fake_deps)
    assert s.stage == Stage.NORMALIZED and s.formulas is None

def test_formulas_requires_diagnosis(fake_deps):
    import pytest
    from tcm_inference.steps import formulas
    with pytest.raises(StepNotReady):
        formulas.run(InferenceState.new("s"), fake_deps)
```

**Step 2: 失败 → 实现**

```python
# steps/base.py
class StepNotReady(Exception):
    def __init__(self, code: str, detail: str = ""):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")
```

每步实现 `precheck(state)` + `run(state, deps) -> InferenceState`，严格按设计 6.2/6.3：证据变更清空下游；`formulas` 前检查档位与确证原子；`ancient` 失败只记 audit 不影响结论。

**Step 3: 跑通**

Run: `uv run pytest tests/test_steps_flow.py -q` → PASS

**Step 4: 提交**

```bash
git add src/tcm_inference/steps tests/test_steps_flow.py
git commit -m "feat(steps): 六步流程与下游失效联动"
```

---

## Phase 4 · 检索与 LLM

### Task 12: ONNX Embedding 与向量构建

**Files:**
- Create: `src/tcm_inference/retrieval/onnx_embed.py`、`etl/build_vectors.py`
- Test: `tests/test_onnx_embed.py`（无 ONNX 文件时 skip）

**Step 1: 写测试**

```python
import os, pytest
pytestmark = pytest.mark.skipif(not os.getenv("TCM_EMBED_ONNX_PATH"), reason="需要 ONNX")

def test_encode_shape_and_norm():
    from tcm_inference.retrieval.onnx_embed import OnnxEmbeddings
    e = OnnxEmbeddings(os.environ["TCM_EMBED_ONNX_PATH"])
    v = e.embed_query("胃脘痞满")
    import numpy as np
    assert v.shape == (512,) and abs(np.linalg.norm(v) - 1) < 1e-3
```

**Step 2: 失败 → 实现**

`OnnxEmbeddings` 实现 `langchain_core.embeddings.Embeddings`（`embed_documents/embed_query`），用 `tokenizers` 加载同目录 tokenizer.json，CLS pooling + L2 normalize；`build_vectors.py` 读 corpus，批量编码，写 `vectors.npy` + `vectors.manifest.json`（model/dim/normalize/corpus_sha256）。

**Step 3: 生成 ONNX（在 tongue/py310 环境，有 torch）**

```bash
/d/workspace/env/miniconda3/envs/py310/python.exe -m pip install -q "optimum[exporters]"
mkdir -p /d/workspace/src/tcm_backend/inference/artifacts/bge-small-zh-v1.5
OUT=/d/workspace/src/tcm_backend/inference/artifacts/bge-small-zh-v1.5
/d/workspace/env/miniconda3/envs/py310/python.exe -m optimum.exporters.onnx --model BAAI/bge-small-zh-v1.5 --task feature-extraction "$OUT"
```
导出目录应含 `model.onnx` 与 `tokenizer.json`；把 `TCM_EMBED_ONNX_PATH` 指到 `model.onnx`。
完成后跑 Task 12 测试，并抽样与 torch 向量比对余弦 ≥0.999（脚本写在 `etl/compare_onnx.py`）。

**Step 4: 跑通并提交**

```bash
git add src/tcm_inference/retrieval etl/build_vectors.py tests/test_onnx_embed.py
git commit -m "feat(retrieval): ONNX bge 与向量产物构建"
```

---

### Task 13: 古籍检索与 LLM 适配

**Files:**
- Create: `src/tcm_inference/retrieval/ancient.py`、`src/tcm_inference/llm/chat.py`、`src/tcm_inference/llm/atoms.py`、`src/tcm_inference/llm/fusion.py`
- Test: `tests/test_llm_fakes.py`

**Step 1: 写测试（用 FakeChatModel，不联网）**

```python
def test_atom_selection_rejects_unknown_names(fake_chat):
    from tcm_inference.llm.atoms import select_atoms
    fake_chat.set_reply('{"atoms":[{"name":"不存在","confidence":0.9}]}')
    hits = select_atoms("胃胀", ["胃脘痞满"], fake_chat)
    assert hits == []
```

**Step 2: 失败 → 实现**

- `chat.py`：`ChatOpenAI(model=..., base_url=..., api_key=...)` 工厂；`with_structured_output` 包装
- `atoms.py`：短清单渲染 + 结构化输出 + 名称白名单 + 未知比例 >30% 作废
- `fusion.py`：判定 `strong_match/match/weak/invalid`，硬上限 3 首
- `ancient.py`：复制原型的 `rank_ancient` 与 `recall`，向量库用 `InMemoryVectorStore`，索引来自 bundle 的 `ancient_index.json` + `vectors.npy`

**Step 3: 跑通并提交**

Run: `uv run pytest tests/test_llm_fakes.py -q` → PASS

```bash
git add src/tcm_inference/retrieval/ancient.py src/tcm_inference/llm tests/test_llm_fakes.py
git commit -m "feat: 古籍检索与 LLM 结构化适配（名称白名单）"
```

---

### Task 14: service 与 55 例回放

**Files:**
- Create: `src/tcm_inference/service.py`、`src/tcm_inference/cli.py`
- Test: `tests/test_replay.py`
- Fixture: `tests/fixtures/gold_cases.jsonl`（从原型 `eval/cases.jsonl` 复制，55 条）

**Step 1: 写回放测试**

```python
def test_replay_matches_baseline(fake_service):
    rows = [json.loads(l) for l in open("tests/fixtures/gold_cases.jsonl", encoding="utf-8")]
    ok = tier = 0
    for r in rows:
        s = fake_service.run_case(r)
        ok += int(s.diagnosis.top_syndrome == r["expected"]["syndrome"])
        tier += int(s.diagnosis.top_tier == r["expected"]["tier"])
    assert ok == 51 and tier == 51
```

**Step 2: 失败 → 实现**

`service.py` 暴露 `run_until(state, target, deps)`、`submit_text/submit_evidence/submit_clicked`、`diagnose/followup/formulas/finalize`；`cli.py` 提供 `bootstrap`、`diagnose --text`、`state --json`。

**Step 3: 跑通**

Run: `uv run pytest tests/test_replay.py -q` → PASS

**Step 4: 提交**

```bash
git add src/tcm_inference/service.py src/tcm_inference/cli.py tests/test_replay.py tests/fixtures/gold_cases.jsonl
git commit -m "feat(service): 状态机编排与 55 例回放（51/51、51/52）"
```

---

## Phase 5 · tongue

### Task 15: 抽取舌象推理

**Files:**
- Create: `tongue/src/tcm_tongue/{model.py,predictor.py,quality.py,thresholds.py,cli.py}`
- Copy: `contracts/tongue_atoms.v1.json`
- Test: `tests/test_contract.py`、`tests/test_quality.py`

**Step 1: 建仓库并复制**

```bash
mkdir -p /d/workspace/src/tcm_backend/tongue
cd /d/workspace/src/tcm_backend/tongue && git init -b main
mkdir -p src/tcm_tongue models contracts tests
cp /d/workspace/src/tongue-train/src/model.py src/tcm_tongue/model.py
cp /d/workspace/src/tongue-train/configs/shape_thresholds.json src/tcm_tongue/thresholds.json
```

`predictor.py`：从 `tongue-train/src/predict_dual.py` 抽加载与前向，去掉 argparse/打印；`quality.py` 复制原型 `agent/tongue_quality.py`（改 import）。

**Step 2: 契约测试**

```python
import json, jsonschema
def test_payload_matches_schema():
    schema = json.load(open("contracts/tongue_atoms.v1.json", encoding="utf-8"))
    payload = {"schema_version": "tongue_atoms.v1", "atoms": [], "status": {},
               "quality": {"level": "ok", "issues": []},
               "model_versions": {}, "elapsed_ms": 0}
    jsonschema.validate(payload, schema)
```

**Step 3: 依赖与 CLI**

py310 环境没有 pytest/jsonschema，先补（不影响 torch）：

```bash
uv pip install --python /d/workspace/env/miniconda3/envs/py310/python.exe pytest jsonschema
```

`requirements.in` 写 `torch>=2.0`、`torchvision>=0.15`、`numpy`、`Pillow`；用 `uv pip compile requirements.in -o requirements.lock`（在 py310 环境）；安装：

```bash
uv pip install --python /d/workspace/env/miniconda3/envs/py310/python.exe -r requirements.lock
```

CLI：`python -m tcm_tongue.cli img.jpg --json` 输出契约 payload。

**Step 4: 跑通并提交**

Run: `/d/workspace/env/miniconda3/envs/py310/python.exe -m pytest tests -q` → PASS

```bash
git add -A && git commit -m "feat(tongue): 只推理的舌象服务与契约"
```

---

## Phase 6 · 验收

### Task 16: 端到端验收与文档

**Files:**
- Create: `inference/scripts/acceptance.py`、`inference/README.md`、`inference/docs/{architecture,offline,decisions}.md`

**Step 1: 验收脚本**

`acceptance.py` 依次执行：`load_bundle → 检查图中 bundle_version → 55 例回放 → 打印指标`；非零退出码表示不达标。

**Step 2: 真实环境跑**

```bash
export TCM_BUNDLE_DIR=/d/workspace/src/tcm/dist/bundle-2026.11.23.1
uv run python -m etl.import_graph && uv run python -m etl.build_vectors && uv run python -m etl.verify
uv run python scripts/acceptance.py
```
Expected: `top1=51/51 tier=51/52 pair=2/2`，退出码 0。

**Step 3: 反例验收**

```bash
uv run python -c "
from pathlib import Path
p=Path('bundle/corpus/corpus.jsonl'); p.write_text(p.read_text(encoding='utf-8')+'x\n',encoding='utf-8')"
uv run python -m etl.import_graph
```
Expected: 非零退出，报 `sha256 不匹配`

**Step 4: 提交**

```bash
git add scripts/acceptance.py README.md docs
git commit -m "docs: 验收脚本、部署说明与设计取舍"
```

---

## 验收清单

- [ ] 55 例：Top-1 51/51、档位 51/52、配对 2/2
- [ ] `grep -rn "knowledge/" src/` 无命中
- [ ] Neo4j 断开时 `bootstrap` 非零退出
- [ ] 改一个字节后 `bootstrap` 拒绝
- [ ] 空环境 `bootstrap` ≤10 分钟
- [ ] tongue CLI payload 通过 schema 校验
- [ ] 两个仓库各自 `pytest` 全绿
