"""Exercise Phase 2 contracts with fictional rows and local temporary files."""

from pathlib import Path

import pytest

from src import data_preparation as prep
from src.preprocessing import duplicate_key, preprocess_text


def faq(**updates: str) -> prep.Row:
    return {
        "faq_id": "faq-001", "question": "Where is my tuition bill?",
        "answer": "A fictional example answer.", "intent": "tuition_payments",
        "source_document": "fixture.pdf", "source_page": "1", "source_url": "",
        "verification_status": "historical_unverified", "verified_on": "", **updates,
    }


def query(**updates: str) -> prep.Row:
    return {
        "query_id": "intent-001", "text": "Where do I find my tuition bill?",
        "intent": "tuition_payments", "source_faq_id": "", "group_id": "scenario-001",
        "example_origin": "synthetic", "split": "train", **updates,
    }


def test_schema_and_unicode_csv_round_trip(tmp_path: Path) -> None:
    rows = [query(text='Would the “Fees” tab show an invoice, or a receipt?')]
    path = tmp_path / "queries.csv"
    path.write_bytes(prep.csv_bytes(rows, prep.INTENT_FIELDS))
    assert prep.read_csv(path, prep.INTENT_FIELDS) == rows
    prep.validate_queries(rows, {})
    prep.validate_faqs([faq()], {"fixture.pdf": 1})


def test_csv_rejects_unexpected_headers(tmp_path: Path) -> None:
    path = tmp_path / "queries.csv"
    path.write_text("query_id,text\nintent-001,hi\n", encoding="utf-8")
    with pytest.raises(ValueError, match="headers"):
        prep.read_csv(path, prep.INTENT_FIELDS)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"text": ""}, "Missing query text"),
        ({"text": "?! "}, "Missing query text"),
        ({"intent": "student_records_requests"}, "Invalid intent"),
        ({"intent": "miscellaneous"}, "Invalid intent"),
        ({"query_id": ""}, "invalid query_id"),
        ({"group_id": ""}, "Invalid ID, group or split"),
        ({"group_id": "faq-001"}, "Invalid independent group"),
        ({"split": "dev"}, "Invalid ID, group or split"),
        ({"example_origin": "real_chat"}, "Invalid origin"),
        ({"example_origin": "faq_source"}, "Missing FAQ reference"),
        ({"text": 42}, "Invalid schema or value type"),
    ],
)
def test_invalid_query_fields(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        prep.validate_queries([query(**changes)], {})


def test_missing_schema_column() -> None:
    row = query()
    del row["example_origin"]
    with pytest.raises(ValueError, match="schema"):
        prep.validate_queries([row], {})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source_page": "0"}, "source reference"),
        ({"source_page": "3"}, "source reference"),
        ({"source_document": "missing.pdf"}, "source reference"),
        ({"answer": " "}, "missing FAQ fields"),
        ({"verification_status": "verified_current"}, "historical verification status"),
        ({"source_url": "https://example.test"}, "current verification fields"),
    ],
)
def test_invalid_faqs(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        prep.validate_faqs([faq(**changes)], {"fixture.pdf": 2})


def test_duplicate_id() -> None:
    with pytest.raises(ValueError, match="Duplicate query_id"):
        prep.validate_queries([query(), query(text="Any fees due today?")], {})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({}, "Duplicate normalized query"),
        ({"intent": "course_registration"}, "Conflicting labels"),
        ({"split": "validation"}, "text leakage"),
    ],
)
def test_duplicate_and_conflicting_text(changes: dict, message: str) -> None:
    other = query(query_id="intent-002", group_id="scenario-002",
                  text="WHERE do I find my tuition bill!", **changes)
    with pytest.raises(ValueError, match=message):
        prep.validate_queries([query(), other], {})


def test_group_cannot_cross_splits() -> None:
    other = query(query_id="intent-002", text="Where is my invoice?", split="test")
    with pytest.raises(ValueError, match="Group crosses"):
        prep.validate_queries([query(), other], {})


def test_group_cannot_cross_labels() -> None:
    other = query(query_id="intent-002", text="Can I add a course?", intent="course_registration")
    with pytest.raises(ValueError, match="Group crosses"):
        prep.validate_queries([query(), other], {})


def test_faq_reference_and_group_must_resolve() -> None:
    faqs = {"faq-001": faq()}
    prep.validate_queries([query(group_id="faq-001", source_faq_id="faq-001")], faqs)
    for source, group in (("faq-999", "faq-999"), ("faq-001", "scenario-001")):
        with pytest.raises(ValueError, match="Invalid FAQ reference"):
            prep.validate_queries([query(source_faq_id=source, group_id=group)], faqs)
    with pytest.raises(ValueError, match="Invalid FAQ provenance"):
        prep.validate_queries([query(source_faq_id="faq-001", group_id="faq-001",
                                    example_origin="faq_source")], faqs)


def test_group_split_is_deterministic_stratified_and_keeps_variants() -> None:
    rows = [
        query(group_id=f"scenario-{index:03}", intent=label, text=f"Fictional query {index} variant {variant}")
        for label, start in (("tuition_payments", 1), ("course_registration", 11))
        for index in range(start, start + 10) for variant in (1, 2)
    ]
    assignments = prep.assign_groups(rows, "intent", prep.INTENT_RATIOS)
    assert assignments == prep.assign_groups(list(reversed(rows)), "intent", prep.INTENT_RATIOS)
    assert len(assignments) == 20
    assert sum(split == "train" for split in assignments.values()) == 14
    for label in ("tuition_payments", "course_registration"):
        assert {assignments[row["group_id"]] for row in rows if row["intent"] == label} == set(prep.INTENT_RATIOS)


def test_split_rejects_underrepresented_label() -> None:
    with pytest.raises(ValueError, match="Insufficient independent groups"):
        prep.assign_groups([query(), query(group_id="scenario-002")], "intent", prep.INTENT_RATIOS)


def test_fallback_is_validation_and_test_only() -> None:
    row = {
        "query_id": "fallback-001-01", "text": "Where do I buy a bicycle?",
        "case_type": "out_of_scope", "group_id": "fallback-001", "example_origin": "synthetic", "split": "test",
    }
    prep.validate_queries([row], {}, fallback=True)
    with pytest.raises(ValueError, match="split"):
        prep.validate_queries([{**row, "split": "train"}], {}, fallback=True)


def test_near_duplicate_audit_flags_cross_group_only() -> None:
    similar = query(query_id="intent-002", group_id="scenario-002", text="Where do I find my tuition bills?")
    assert prep.near_duplicate_pairs([query(), similar]) == {("scenario-001", "scenario-002")}
    assert prep.near_duplicate_pairs([query(), {**similar, "group_id": "scenario-001"}]) == set()


def test_text_preprocessing_preserves_negation_and_punctuation() -> None:
    original = "  I  can’t\nsee my timetable!  "
    assert preprocess_text(original) == "I can’t see my timetable!"
    assert duplicate_key(original) == duplicate_key("I can't see MY timetable.")
    assert duplicate_key(original) != duplicate_key("I can see my timetable.")


def test_extraction_keeps_span_and_conflicting_secondary_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prep, "read_faq_documents", lambda *_: {
        "fictional.pdf": [["A question?", "First part"], ["Repeated heading", "second part."]],
        "alternate.pdf": [["A similar question?", "Different answer."]],
    })
    recipe = {
        "sources": [], "extraction_notes": ["Example"],
        "faqs": [{
            "faq_id": "faq-001", "intent": "tuition_payments", "conflict": "The statements differ.",
            "references": [
                {"source_document": "fictional.pdf", "question": [1, 1, 1], "answer": [[1, 2, 2], [2, 2, 2]]},
                {"source_document": "alternate.pdf", "question": [1, 1, 1], "answer": [[1, 2, 2]]},
            ],
        }],
    }
    rows, manifest = prep.extract_faqs(recipe, Path("unused"))
    assert rows[0]["answer"] == "First part second part."
    assert rows[0]["verification_status"] == "conflicting"
    assert manifest["original_counts"] == {"fictional.pdf": 1, "alternate.pdf": 1}
    assert manifest["faq_evidence"]["faq-001"]["references"][1]["answer_text"] == "Different answer."
