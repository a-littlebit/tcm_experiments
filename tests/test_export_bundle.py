import json, hashlib
from pathlib import Path
import pytest
from etl.export_bundle import export

def _fake_tree(tmp: Path):
    (tmp/"knowledge").mkdir(parents=True)
    (tmp/"corpus").mkdir(parents=True)
    (tmp/"index").mkdir(parents=True)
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
