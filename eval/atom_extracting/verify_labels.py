import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "eval" / "atom_extracting"


def load_jsonl(path):
    rows = []
    errors = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{line_no}: {exc}")
    return rows, errors


def item_atoms(item, groups):
    result = set()
    for alternative in item.get("alternatives", []):
        if "atom" in alternative:
            result.add(alternative["atom"])
        elif "group" in alternative:
            result.update(groups[alternative["group"]]["atoms"])
    return result


def syndrome_score(atoms, syndrome, groups):
    primary = sum(
        bool(item_atoms(item, groups) & atoms)
        for item in syndrome.get("primary", [])
    )
    secondary = sum(
        bool(item_atoms(item, groups) & atoms)
        for item in syndrome.get("secondary", [])
    )
    gate = syndrome.get("gate", {})
    confirmed = (
        primary >= gate.get("min_primary", 2)
        and secondary >= gate.get("min_secondary", 2)
    )
    return primary, secondary, confirmed


def expected_syndrome(atoms, syndromes, groups):
    scores = [
        (syndrome["id"], *syndrome_score(atoms, syndrome, groups))
        for syndrome in syndromes
    ]
    confirmed = [score for score in scores if score[3]]
    if len(confirmed) == 1:
        chosen = confirmed[0]
        return chosen[0], [], chosen[1], chosen[2]
    if len(confirmed) > 1:
        ordered = sorted(confirmed)
        return "ambiguous", [score[0] for score in ordered], ordered[0][1], ordered[0][2]
    chosen = max(scores, key=lambda score: (score[1] + score[2], score[1], score[2], score[0]))
    return "insufficient", [], chosen[1], chosen[2]


def main():
    symptoms = json.loads((ROOT / "knowledge" / "l1_symptoms.json").read_text(encoding="utf-8"))
    syndrome_data = json.loads((ROOT / "knowledge" / "syndromes.json").read_text(encoding="utf-8"))
    valid_atoms = {item["id"] for item in symptoms["symptoms"]}
    source_a, errors = load_jsonl(HERE / "q_a.jsonl")
    source_b, more_errors = load_jsonl(HERE / "q_b.jsonl")
    errors.extend(more_errors)
    source_by_id = {
        f"A-{row['id']}": row for row in source_a
    } | {
        f"B-{row['id']}": row for row in source_b
    }

    labeled = []
    for filename in ("labeled_a.jsonl", "labeled_b.jsonl", "labeled_all.jsonl"):
        rows, file_errors = load_jsonl(HERE / filename)
        errors.extend(file_errors)
        if filename != "labeled_all.jsonl":
            labeled.extend(rows)

    mismatches = []
    ids = []
    atom_counts = Counter()
    split_counts = Counter()
    kind_counts = Counter()
    oov_count = 0
    ambiguous_count = 0
    for row in labeled:
        row_id = row.get("id")
        ids.append(row_id)
        source = source_by_id.get(row_id)
        if source is None:
            mismatches.append(f"{row_id}: missing source row")
        else:
            if row.get("text") != source["text"]:
                mismatches.append(f"{row_id}: text differs from source")
        atoms = set(row.get("atoms", []))
        unknown = atoms - valid_atoms
        if unknown:
            mismatches.append(f"{row_id}: unknown atoms {sorted(unknown)}")
        expected = expected_syndrome(atoms, syndrome_data["syndromes"], syndrome_data["groups"])
        actual = (row.get("syndrome"), row.get("syndrome_alt", []), row.get("m"), row.get("s"))
        if actual != expected:
            mismatches.append(f"{row_id}: expected {expected}, got {actual}")
        expected_split = (
            "dev"
            if int(hashlib.sha256(row["text"].encode("utf-8")).hexdigest()[:8], 16) % 10 < 6
            else "holdout"
        )
        if row.get("split") != expected_split:
            mismatches.append(f"{row_id}: split differs from sha256 rule")
        if row.get("kind") != ("pos" if atoms else "neg"):
            mismatches.append(f"{row_id}: kind differs from atoms")
        atom_counts.update(atoms)
        split_counts[row.get("split")] += 1
        kind_counts[row.get("kind")] += 1
        oov_count += len(row.get("oov", []))
        ambiguous_count += row.get("syndrome") == "ambiguous"

    duplicate_ids = [row_id for row_id, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        errors.append(f"duplicate labeled IDs: {sorted(duplicate_ids)}")
    if len(labeled) != len(source_a) + len(source_b):
        errors.append(f"row count: labeled={len(labeled)} source={len(source_a) + len(source_b)}")

    print(f"rows={len(labeled)}")
    print(f"dev={split_counts['dev']} holdout={split_counts['holdout']}")
    print(f"pos={kind_counts['pos']} neg={kind_counts['neg']}")
    print(f"atoms_total={sum(atom_counts.values())}")
    print(f"ambiguous={ambiguous_count} oov_entries={oov_count}")
    print("zero_count_atoms=" + json.dumps(sorted(valid_atoms - atom_counts.keys()), ensure_ascii=False))
    print("atom_counts=" + json.dumps(dict(sorted(atom_counts.items())), ensure_ascii=False))
    print("errors=" + json.dumps(errors, ensure_ascii=False))
    print("mismatches=" + json.dumps(mismatches, ensure_ascii=False))
    return 1 if errors or mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
