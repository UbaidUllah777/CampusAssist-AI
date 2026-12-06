"""Check paired counts, lexical separation and frozen validation selection."""

from collections import Counter

import pytest

from src import evaluate_faq_v2 as evaluation
from src.data_preparation import json_bytes
from src.evaluate_faq import choose_config, count_metrics
from src.faq_retrieval_v2 import VARIANTS


def record(key, decision, expected="match"):
    return {"query_id": key, "expected_action": expected, "outcome": decision}


def test_paired_keeps_wrong_faq_distinct_from_unsafe_acceptance():
    base = [
        record("a", "over_abstention"), record("b", "correct_match"), record("c", "correct_abstention", "abstain"),
        record("d", "correct_abstention", "abstain"), record("e", "correct_match"),
    ]
    v2 = [
        record("a", "correct_match"), record("b", "wrong_faq"), record("c", "unsafe_acceptance", "abstain"),
        record("d", "correct_abstention", "abstain"), record("e", "correct_match"),
    ]
    paired = evaluation.paired(base, v2)
    assert paired["improved"] == 1 and paired["worsened"] == 2
    assert paired["new_wrong_faq"] == paired["new_unsafe_acceptance"] == 1
    assert paired["both_correct_matches"] == paired["both_correct_abstentions"] == 1
    assert paired["remaining_v2_errors"] == 2
    with pytest.raises(ValueError, match="same labeled queries"):
        evaluation.paired(base, v2[::-1])


def test_metric_counts_and_undefined_precision():
    report = count_metrics(Counter(correct_abstention=4, over_abstention=2))
    assert report["counts"] == dict(N=6, S=2, U=4, A=0, C=0, W=0, F=0)
    assert report["metrics"]["accepted_answer_precision"] == {"numerator": 0, "denominator": 0, "value": None}


def test_near_duplicate_audit_rejects_prior_and_cross_group_copy():
    rows = [
        {"query_id": "eval-001", "group_id": "group-one", "text": "Where are the falcon training practice forms?"},
        {"query_id": "eval-002", "group_id": "group-two", "text": "Where are the falcon training practice forms now?"},
    ]
    sources = {"aliases": ["Where are the falcon training practice forms today?"]}
    flags = evaluation.audit_near_duplicates(rows, sources)
    assert {flag["source"] for flag in flags} == {"aliases", "fresh_other_group"}
    rows[1]["group_id"] = rows[0]["group_id"]
    assert not evaluation.audit_near_duplicates(rows, {})


def candidate(variant, correct=4):
    return {
        "counts": dict(S=10, C=correct, U=10, A=correct, W=0, F=0),
        "settings": dict(variant=variant, min_similarity=0.30, min_margin=0.05),
        "contract_violations": {"affected_queries": 0},
    }


def test_variant_tie_break_and_no_empty_success():
    options = [candidate(variant) for variant in VARIANTS]
    assert choose_config(options) == (options[0], "criteria_met")
    with pytest.raises(ValueError, match="No candidate"):
        choose_config([candidate("global", correct=0)])


def test_selection_reads_validation_only(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "load_rows", lambda path: [{"split": "test"}])
    with pytest.raises(ValueError, match="only validation"):
        evaluation.validation_rows(tmp_path)
    accessed = []
    def load(path):
        accessed.append(path.name)
        return [{"split": "validation"}]
    monkeypatch.setattr(evaluation, "load_rows", load)
    assert evaluation.validation_rows(tmp_path) == [{"split": "validation"}]
    assert accessed == ["validation.csv"]


def test_frozen_dataset_rejects_changed_assignments(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "check_plan", lambda root: {})
    folder = tmp_path / evaluation.LOCAL
    folder.mkdir(parents=True)
    plan = tmp_path / evaluation.PLAN
    plan.write_bytes(b"frozen protocol")
    for name in evaluation.CORPUS_FILES:
        (folder / name).write_bytes(b"frozen")
    files = {name: evaluation.file_hash(folder / name) for name in evaluation.CORPUS_FILES}
    document = {"preregistration_sha256": evaluation.file_hash(plan), "files_sha256": files}
    (tmp_path / evaluation.DATASET).write_bytes(json_bytes(document))
    assert evaluation.check_dataset_files(tmp_path) == document
    (folder / "group_assignments.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed frozen corpus"):
        evaluation.check_dataset_files(tmp_path)
