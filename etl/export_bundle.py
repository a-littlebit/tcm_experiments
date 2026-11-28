# etl/export_bundle.py
from __future__ import annotations
import hashlib, json, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 包内路径 → 原型仓库内的实际路径。
# 语料与索引在原型里位于 .cache/，包内归到 corpus/ 与 index/，便于消费方定位。
SOURCES = {
    "knowledge/l1_symptoms.json": "knowledge/l1_symptoms.json",
    "knowledge/syndromes.json": "knowledge/syndromes.json",
    "knowledge/herb_properties.json": "knowledge/herb_properties.json",
    "knowledge/safety_rules.json": "knowledge/safety_rules.json",
    "knowledge/colloquial_expansions.json": "knowledge/colloquial_expansions.json",
    "knowledge/symptom_patterns.json": "knowledge/symptom_patterns.json",
    "knowledge/syndrome_function_map.json": "knowledge/syndrome_function_map.json",
    "knowledge/treatment_lexemes.json": "knowledge/treatment_lexemes.json",
    "corpus/corpus.jsonl": ".cache/corpus.jsonl",
    "index/ancient_index.json": ".cache/ancient_index.json",
}
REQUIRED = list(SOURCES)
SCHEMA = "tcm_bundle.v1"

def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# 索引里的版本戳 → 对应源文件。缺一不可：只要有一个源变了，索引就作废。
STAMP_FILES = {
    "l1_symptoms": "knowledge/l1_symptoms.json",
    "syndromes": "knowledge/syndromes.json",
    "herb_properties": "knowledge/herb_properties.json",
    "syndrome_function_map": "knowledge/syndrome_function_map.json",
    "corpus": ".cache/corpus.jsonl",
}


def _stale_reason(root: Path) -> str | None:
    """索引版本戳必须与当前知识/语料一致，否则拒绝打包。"""
    idx = json.loads((root/".cache"/"ancient_index.json").read_text(encoding="utf-8"))
    stamps = idx.get("source_hashes") or {}
    for key, rel in STAMP_FILES.items():
        want = stamps.get(key)
        got = _sha(root/rel)[:16]
        if want and want != got:
            return (f"{rel} 与索引版本戳不一致（索引 {want} / 当前 {got}），"
                    f"请重跑 etl/build_ancient_index.py")
    return None

def export(root: Path, out: Path, version: str | None = None) -> dict:
    root, out = Path(root), Path(out)
    reason = _stale_reason(root)
    if reason:
        raise SystemExit(reason)
    missing = [src for src in SOURCES.values() if not (root/src).exists()]
    if missing:
        raise SystemExit(f"缺少文件：{missing}")
    tmp = out.parent / (out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    files = []
    for rel, src in SOURCES.items():
        dst = tmp/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/src, dst)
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
    bundle = Path(bundle)
    m = json.loads((bundle/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version") != SCHEMA:
        raise ValueError(f"schema_version 不支持：{m.get('schema_version')}")
    listed = {f["path"] for f in m["files"]}
    if missing := set(REQUIRED) - listed:
        raise ValueError(f"manifest 缺少必需文件：{sorted(missing)}")
    actual = {str(p.relative_to(bundle)).replace("\\", "/")
              for p in bundle.rglob("*") if p.is_file() and p.name != "manifest.json"}
    if extra := actual - listed:
        raise ValueError(f"manifest 未覆盖的文件：{sorted(extra)}")
    for f in m["files"]:
        p = Path(bundle)/f["path"]
        if _sha(p) != f["sha256"]:
            raise ValueError(f"sha256 不匹配：{f['path']}")
        if p.stat().st_size != f["bytes"]:
            raise ValueError(f"bytes 不匹配：{f['path']}")
    return m

def _counts(root: Path) -> dict:
    """root 是**包目录**（不是原型目录），所以用包内路径。"""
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
