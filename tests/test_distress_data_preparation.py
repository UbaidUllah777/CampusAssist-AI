import csv
import json

import pytest

from src import distress_data_preparation as prep


@pytest.fixture
def examples():
    phrases = [
        "Where is the room booking desk?",
        "Could I swap my Thursday tutorial?",
        "When is the next bus to campus?",
        "I feel unsafe staying in my flat tonight",
        "Barely sleeping since my sibling died",
        "Please find someone to sit with me while I calm down",
    ]
    return [
        {"query_id": f"distress-{i:03d}-01", "group_id": f"distress-g{i:03d}",
         "text": text, "distress_label": i // 3, "example_origin": "synthetic"}
        for i, text in enumerate(phrases)
    ]


def assigned(examples):
    mapping = prep.assign_splits(examples)
    return [{**row, "split": mapping[row["group_id"]]} for row in examples]


@pytest.mark.parametrize(("change", "message"), [
    ({"text": " \t "}, "Empty"),
    ({"text": 123}, "Empty"),
    ({"distress_label": 2}, "Invalid binary"),
    ({"distress_label": True}, "Invalid binary"),
    ({"example_origin": "human_verified"}, "Invalid origin"),
    ({"query_id": "row-000"}, "Invalid distress query ID"),
    ({"group_id": "scenario-000"}, "Invalid scenario group"),
    ({"split": "dev"}, "Invalid split"),
])
def test_rejects_invalid_values(examples, change, message):
    rows = assigned(examples)
    rows[0].update(change)
    with pytest.raises(ValueError, match=message):
        prep.validate_rows(rows)


def test_required_schema_and_csv_round_trip(tmp_path, examples):
    rows = assigned(examples)
    path = tmp_path / "fictional.csv"
    path.write_bytes(prep.csv_bytes(rows))
    assert prep.read_dataset(path) == rows
    with path.open(newline="", encoding="utf-8") as handle:
        assert tuple(next(csv.reader(handle))) == prep.FIELDS


def test_missing_column(examples, tmp_path):
    rows = assigned(examples)
    del rows[0]["text"]
    with pytest.raises(ValueError, match="schema"):
        prep.validate_rows(rows)
    path = tmp_path / "wrong.csv"
    path.write_text("query_id,distress_label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="headers"):
        prep.read_dataset(path)


def test_duplicate_identifier(examples):
    rows = assigned(examples)
    rows[1]["query_id"] = rows[0]["query_id"]
    with pytest.raises(ValueError, match="Duplicate query ID"):
        prep.validate_rows(rows)


@pytest.mark.parametrize(("index", "message"), [(1, "Normalized duplicate"), (3, "Conflicting labels")])
def test_normalized_duplicates(examples, index, message):
    rows = assigned(examples)
    rows[index]["text"] = "  WHERE is the room booking desk!!! "
    with pytest.raises(ValueError, match=message):
        prep.validate_rows(rows)


@pytest.mark.parametrize("same_label", [True, False])
def test_group_leakage_and_label_consistency(examples, same_label):
    rows = assigned(examples)
    index = 1 if same_label else 3
    rows[index]["group_id"] = rows[0]["group_id"]
    with pytest.raises(ValueError, match="group leakage"):
        prep.validate_rows(rows)


def test_deterministic_group_split(examples):
    examples.append({**examples[0], "query_id": "distress-000-02", "text": "Which office handles room reservations?"})
    assert prep.assign_splits(examples) == prep.assign_splits(list(reversed(examples)))
    rows = assigned(examples)
    assert rows[0]["split"] == rows[-1]["split"]
    prep.validate_rows(rows)


def test_requires_class_support(examples):
    with pytest.raises(ValueError, match="class support"):
        prep.assign_splits(examples[:-1])
    rows = assigned(examples)
    rows[0]["split"] = rows[1]["split"]
    with pytest.raises(ValueError, match="class support"):
        prep.validate_rows(rows)


def test_refuses_identical_reference_pairs(examples, tmp_path):
    path = tmp_path / prep.REFERENCES["intent"]
    path.parent.mkdir(parents=True)
    path.write_text("text\nWHERE is the room booking desk?\n", encoding="utf-8")
    result = prep.audit_overlap(assigned(examples), tmp_path)["references"]["intent"]
    assert result["exact_pairs"] == 1
    assert result["near_pairs"] == 0


def test_reports_cross_split_near_duplicates(examples, tmp_path):
    rows = assigned(examples)
    rows[1]["text"] = "Where is the room booking desk today?"
    audit = prep.audit_overlap(rows, tmp_path)
    assert audit["cross_group_near_pairs"] == audit["cross_split_near_pairs"] == 1


def write_reference(root, name, column, text):
    path = root / prep.REFERENCES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{column}\n{text}\n", encoding="utf-8")
    return path


@pytest.fixture
def frozen_root(tmp_path, examples):
    private = tmp_path / prep.PRIVATE
    private.mkdir(parents=True)
    guide = tmp_path / prep.GUIDE
    guide.parent.mkdir()
    guide.write_text("Synthetic test guide", encoding="utf-8")
    source = private / "scenarios.txt"
    source.write_text("\n".join(
        f"{i:02}|{row['distress_label']}|fixture|Fictional QA case|{row['text']}"
        for i, row in enumerate(examples)
    ), encoding="utf-8")
    write_reference(tmp_path, "intent", "text", "Registration notifications arrive by email")
    write_reference(tmp_path, "fallback", "text", "Are the chemistry goggles available for purchase?")
    prep.rebuild(tmp_path)
    return tmp_path


def test_rebuild_and_frozen_hash_verification(frozen_root):
    tmp_path = frozen_root
    private = tmp_path / prep.PRIVATE
    source = private / "scenarios.txt"
    assert prep.rebuild(tmp_path) == prep.rebuild(tmp_path, verify=True)
    manifest = json.loads((private / "freeze.json").read_bytes())
    dataset = tmp_path / prep.DATASET
    assert manifest["generated_sha256"][prep.DATASET.as_posix()] == prep.digest(dataset.read_bytes())
    dataset.write_bytes(dataset.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen output changed"):
        prep.rebuild(tmp_path, verify=True)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        prep.rebuild(tmp_path)
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from the frozen"):
        prep.rebuild(tmp_path, verify=True)


@pytest.mark.parametrize("legacy", [False, True])
def test_new_nonoverlapping_faq_reference_keeps_freeze_verifiable(frozen_root, legacy):
    root = frozen_root
    if legacy:
        content = (root / prep.REPORT).read_bytes().replace(
            b"not_run_separate_optional_audit", b"blocked_missing_reference"
        )
        (root / prep.REPORT).write_bytes(content)
        manifest = json.loads((root / prep.FREEZE).read_bytes())
        manifest["generated_sha256"][prep.REPORT.as_posix()] = prep.digest(content)
        (root / prep.FREEZE).write_bytes(prep.json_bytes(manifest))

    paths = (prep.FREEZE, prep.REPORT, prep.DATASET, prep.PRIVATE / "split_assignments.json")
    before = {path: (root / path).read_bytes() for path in paths}
    write_reference(root, "faq_knowledge_base", "question", "Can bicycles use the north entrance?")
    assert prep.rebuild(root, verify=True) == prep.rebuild(root)
    path, audit = prep.audit_optional(root)
    assert prep.audit_optional(root) == (path, audit)
    assert path.stem == prep.digest(path.read_bytes())
    assert audit["references"]["faq_knowledge_base"]["status"] == "checked"
    assert audit["references"]["faq_v2_test"]["status"] == "blocked_missing_reference"
    assert not audit["integration_review_blocked"]
    assert {path: (root / path).read_bytes() for path in paths} == before


@pytest.mark.parametrize(("text", "kind"), [
    ("WHERE is the room booking desk?", "exact"),
    ("Where is the room booking desk today?", "near"),
])
def test_new_optional_overlap_blocks_integration_without_invalidating_freeze(frozen_root, text, kind):
    root = frozen_root
    missing_path, missing_audit = prep.audit_optional(root)
    write_reference(root, "faq_knowledge_base", "question", text)
    path, audit = prep.audit_optional(root)
    assert path != missing_path
    assert missing_path.read_bytes() == prep.json_bytes(missing_audit)
    assert audit["integration_review_blocked"]
    result = audit["references"]["faq_knowledge_base"]
    assert result[f"{kind}_pairs"] == 1
    assert result["private_candidates"] == [("distress-000-01", 1, kind)]
    assert text.encode() not in path.read_bytes()
    prep.rebuild(root, verify=True)


@pytest.mark.parametrize("name", ["intent", "fallback"])
def test_frozen_required_reference_hash_mismatch_blocks_verification(frozen_root, name):
    path = frozen_root / prep.REFERENCES[name]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"Frozen reference SHA-256 mismatch: {name}"):
        prep.rebuild(frozen_root, verify=True)
    with pytest.raises(ValueError, match=f"Frozen reference SHA-256 mismatch: {name}"):
        prep.audit_optional(frozen_root)


def test_untrusted_historical_report_cannot_change_reference_scope(frozen_root):
    report = frozen_root / prep.REPORT
    data = json.loads(report.read_bytes())
    data["audit"]["references"]["intent"] = {"status": "blocked_missing_reference"}
    report.write_bytes(prep.json_bytes(data))
    with pytest.raises(ValueError, match="Frozen aggregate report SHA-256 mismatch"):
        prep.rebuild(frozen_root, verify=True)
