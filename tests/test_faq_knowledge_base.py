"""Validate the reviewed FAQ builder with fictional local data."""

from copy import deepcopy
from datetime import date
import csv
import json
import sys

import pytest

from src.data_preparation import DEFERRED_FAQ_LABEL, FAQ_FIELDS, LABELS, csv_bytes, json_bytes
from src.faq_knowledge_base import CANONICAL_IDS, VERIFIED, build, main


CHECKED = date(2026, 12, 4)
SOURCE = {
    "title": "Fictional policy used in an offline test",
    "url": "https://www.conestogac.on.ca/fictional-test-policy",
    "section": "Test section",
    "effective_context": None,
    "evidence": "Fictional evidence, never an official policy assertion.",
}


@pytest.fixture
def inputs(tmp_path):
    rows = []
    reviews = {}
    for faq_id in CANONICAL_IDS:
        historical = "conflicting" if faq_id == "faq-016" else "historical_unverified"
        intent = DEFERRED_FAQ_LABEL if faq_id == "faq-012" else LABELS[0]
        rows.append({
            "faq_id": faq_id, "question": f"Fictional question {faq_id}?",
            "answer": "Fictional historical response.", "intent": intent,
            "source_document": "RO_FAQ_Winter_2024.pdf", "source_page": "1",
            "verification_status": historical, "verified_on": "", "source_url": "",
        })
        reviews[faq_id] = {
            "topic": "Fictional topic", "question": f"Reviewed fictional question {faq_id}?",
            "answer": "Fictional reviewed response.", "status": VERIFIED,
            "checked_on": CHECKED.isoformat(), "original_status": historical,
            "historical_references": [{"document": "RO_FAQ_Winter_2024.pdf", "page": 1}],
            "scope_type": "deferred" if intent == DEFERRED_FAQ_LABEL else "general",
            "eligibility": "Fictional test students.", "scope": "Offline test only.",
            "limitations": "No advice.", "differences": "Fictional comparison.",
            "justification": "Fictional review.", "redistribution": "Fictional data only.",
            "policy_changed": faq_id == "faq-016",
            "conflict_resolution": "resolved" if historical == "conflicting" else "none",
            "sources": [deepcopy(SOURCE)],
        }
    conflict = reviews["faq-016"]
    conflict["historical_references"].append({"document": "Student_Fees_FAQ_Winter_2024.pdf", "page": 1})
    conflict["sources"].append(SOURCE | {"url": "https://www.ontario.ca/fictional-test-policy"})
    rows.reverse()
    return tmp_path / "seed.csv", tmp_path / "reviews.json", rows, {
        "schema_version": 1, "records": reviews,
    }


def write_inputs(inputs):
    seed_path, review_path, rows, reviews = inputs
    seed_path.write_bytes(csv_bytes(rows, FAQ_FIELDS))
    review_path.write_bytes(json_bytes(reviews))
    return seed_path, review_path


def test_deterministic_canonical_build_and_counts(inputs):
    seed_path, review_path, _, document = inputs
    records = document["records"]
    records["faq-021"].update(status="historical_unverified", scope_type="unsupported", sources=[])
    records["faq-024"].update(status="retired", scope_type="unsupported")
    write_inputs(inputs)
    seed_bytes, review_bytes = seed_path.read_bytes(), review_path.read_bytes()
    rows, metrics = build(seed_path, review_path, today=CHECKED)
    assert (rows, metrics) == build(seed_path, review_path, today=CHECKED)
    assert [row["faq_id"] for row in rows] == list(CANONICAL_IDS)
    assert all(tuple(row) == FAQ_FIELDS for row in rows)
    assert rows[11]["intent"] == DEFERRED_FAQ_LABEL and DEFERRED_FAQ_LABEL not in LABELS
    assert rows[20]["source_url"] == rows[20]["verified_on"] == ""
    assert rows[0]["source_url"] == SOURCE["url"] and rows[0]["verified_on"] == CHECKED.isoformat()
    assert metrics["status_counts"] == {
        "historical_unverified": 1, "verified_current": 22, "conflicting": 0, "retired": 1,
    }
    assert metrics["reviewed_count"] == 24 and metrics["percent_verified"] == 91.67
    assert metrics["active_intent_coverage"]["verified_faq_count"] == 21
    assert metrics["deferred_topic_coverage"]["verified"] == 1
    assert metrics["conflicts_resolved"] == metrics["changed_policy_answers"] == 1
    assert metrics["coverage_gaps"]["nonverified_faq_ids"] == ["faq-021", "faq-024"]
    assert seed_path.read_bytes() == seed_bytes and review_path.read_bytes() == review_bytes


@pytest.mark.parametrize(
    "change,expected",
    [
        (lambda rows: rows.append(rows[0].copy()), "Duplicate faq_id"),
        (lambda rows: rows.pop(), "missing IDs"),
        (lambda rows: rows.append(rows[0] | {"faq_id": "faq-025", "question": "Extra?"}), "extra IDs"),
        (lambda rows: rows[0].update(intent="new_intent"), "Invalid FAQ label"),
        (lambda rows: rows[0].update(intent=DEFERRED_FAQ_LABEL), "only deferred topic"),
        (lambda rows: rows[0].update(answer=" "), "Invalid or missing FAQ fields"),
    ],
)
def test_rejects_invalid_seed_records(inputs, change, expected):
    change(inputs[2])
    seed, review = write_inputs(inputs)
    with pytest.raises(ValueError, match=expected):
        build(seed, review, today=CHECKED)


def test_rejects_wrong_csv_columns_and_unterminated_record(inputs):
    seed, review = write_inputs(inputs)
    original = seed.read_bytes()
    seed.write_bytes(original.replace(b"verification_status", b"status", 1))
    with pytest.raises(ValueError, match="CSV headers"):
        build(seed, review, today=CHECKED)
    seed.write_bytes(original + b'faq-025,"unterminated\n')
    with pytest.raises(csv.Error, match="unexpected end"):
        build(seed, review, today=CHECKED)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("status", "pending", "Invalid verification status"),
        ("status", "verified_current ", "Invalid verification status"),
        ("intent", "tuition_payments", "cannot change the seed intent"),
        ("checked_on", "2026-13-02", "Invalid checked_on"),
        ("checked_on", "2026-12-05", "future checked_on"),
        ("checked_on", "", "Missing or empty checked_on"),
        ("checked_on", " 2026-12-04", "Invalid or future checked_on"),
        ("sources", [], "official provenance"),
        ("sources", "invalid", "Missing sources list"),
        ("sources", [None], "Invalid source evidence"),
        ("sources", [SOURCE | {"evidence": ""}], "Missing or empty evidence"),
        ("sources", [SOURCE | {"url": ""}], "Missing or empty url"),
        ("sources", [SOURCE | {"url": "http://www.conestogac.on.ca/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": "https://www.conestogac.on.ca.evil.example/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": "https://www.conestogac.on.ca@evil.example/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": "https://evil.example@www.conestogac.on.ca/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": "https://www.conestogac.on.ca:444/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": " https://www.conestogac.on.ca/policy"}], "official HTTPS"),
        ("sources", [SOURCE | {"url": "https://www.conestogac.on.ca/policy.pdf"}], "requires a page"),
        ("sources", [SOURCE | {"page": True}], "Invalid evidence page"),
        ("historical_references", [], "original FAQ source and page"),
        ("original_status", "retired", "differs from the seed"),
        ("eligibility", "", "Missing or empty eligibility"),
        ("scope", None, "Missing or empty scope"),
        ("scope_type", "unsupported", "needs a supported scope"),
        ("scope_type", "general ", "Invalid scope"),
        ("question", "???", "Reviewed question must contain alphanumeric content"),
        ("answer", "  ", "Missing or empty answer"),
        ("conflict_resolution", "unresolved", "unresolved conflict"),
        ("conflict_resolution", "none ", "conflict decision"),
    ],
)
def test_rejects_invalid_review_decisions(inputs, field, value, message):
    inputs[3]["records"]["faq-001"][field] = value
    seed, review = write_inputs(inputs)
    with pytest.raises(ValueError, match=f"faq-001:.*{message}"):
        build(seed, review, today=CHECKED)


def test_deferred_review_cannot_become_active(inputs):
    inputs[3]["records"]["faq-012"]["scope_type"] = "general"
    seed, review = write_inputs(inputs)
    with pytest.raises(ValueError, match="faq-012:.*deferred-topic"):
        build(seed, review, today=CHECKED)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("conflict_resolution", "none", "requires an explicit resolution"),
        ("conflict_resolution", "resolved ", "conflict decision"),
        ("sources", [SOURCE], "two official sources"),
        ("historical_references", [{"document": "RO_FAQ_Winter_2024.pdf", "page": 1}], "both documents"),
    ],
)
def test_historical_conflict_requires_explicit_resolution(inputs, field, value, message):
    inputs[3]["records"]["faq-016"][field] = value
    seed, review = write_inputs(inputs)
    with pytest.raises(ValueError, match=f"faq-016:.*{message}"):
        build(seed, review, today=CHECKED)


def test_unresolved_conflict_is_retained_without_current_verification(inputs):
    inputs[3]["records"]["faq-016"].update(status="conflicting", conflict_resolution="unresolved")
    seed, review = write_inputs(inputs)
    rows, metrics = build(seed, review, today=CHECKED)
    assert rows[15]["verification_status"] == "conflicting" and rows[15]["source_url"] == ""
    assert metrics["conflicts_unresolved"] == 1 and metrics["conflicts_resolved"] == 0


def test_missing_and_extra_review_ids_are_rejected(inputs):
    records = inputs[3]["records"]
    records["faq-025"] = records.pop("faq-001")
    seed, review = write_inputs(inputs)
    with pytest.raises(ValueError, match="missing IDs.*faq-001.*extra IDs.*faq-025"):
        build(seed, review, today=CHECKED)


def test_malformed_and_duplicate_review_json_is_rejected(inputs):
    seed, review = write_inputs(inputs)
    review.write_text('{"schema_version":', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        build(seed, review, today=CHECKED)
    review.write_text('{"records": {}, "records": {}, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate review JSON key: records"):
        build(seed, review, today=CHECKED)


def test_cli_build_validate_and_detect_modified_metrics(inputs, monkeypatch):
    seed, review = write_inputs(inputs)
    original = seed.read_bytes()
    output, metrics = seed.with_name("reviewed.csv"), seed.with_name("metrics.json")
    options = ["--seed", str(seed), "--decisions", str(review), "--output", str(output), "--metrics", str(metrics)]
    monkeypatch.setattr(sys, "argv", ["faq_knowledge_base", "build", *options])
    main()
    first_output, first_metrics = output.read_bytes(), metrics.read_bytes()
    main()
    assert output.read_bytes() == first_output and metrics.read_bytes() == first_metrics
    assert seed.read_bytes() == original
    monkeypatch.setattr(sys, "argv", ["faq_knowledge_base", "validate", *options])
    main()
    metrics.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1


def test_cli_refuses_to_overwrite_seed(inputs, monkeypatch):
    seed, review = write_inputs(inputs)
    original = seed.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "faq_knowledge_base", "build", "--seed", str(seed), "--decisions", str(review),
        "--output", str(seed), "--metrics", str(seed.with_suffix(".json")),
    ])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert seed.read_bytes() == original
