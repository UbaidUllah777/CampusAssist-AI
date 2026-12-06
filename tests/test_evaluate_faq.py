"""Exercise the evaluation protocol with small fictional cases."""

from collections import Counter
from dataclasses import asdict
from inspect import signature

import pytest

from src import evaluate_faq as ev
from src.data_preparation import csv_bytes, json_bytes
from src.faq_retrieval import FAQRetriever, RetrievalSettings


INTENT = "tuition_payments"
KB = {
    "faq-001": {"intent": INTENT, "verification_status": "verified_current",
                "answer": "A fictional answer.", "source_url": "https://www.conestogac.on.ca/fictional"},
    "faq-002": {"intent": INTENT, "verification_status": "retired", "answer": "Retired.", "source_url": ""},
}


def row(number=1, **changes):
    return {
        "query_id": f"eval-{number:03}", "text": f"Fictional invoice topic {number}?",
        "supplied_intent": INTENT, "expected_action": "match", "expected_faq_id": "faq-001",
        "case_type": "supported", "group_id": f"group-topic-{number}",
        "example_origin": "ai_authored_fictional", "annotation_reason": "Fictional invoice question.",
    } | changes


@pytest.mark.parametrize(("bad", "message"), [
    ({"expected_faq_id": "faq-002"}, "Expected FAQ"),
    ({"supplied_intent": "student_records_requests"}, "Unsupported intent"),
    ({"expected_action": "abstain"}, "Expected FAQ"),
    ({"case_type": "wrong_intent"}, "Abstention cases"),
    ({"case_type": "other"}, "Unsupported intent or case type"),
    ({"annotation_reason": ""}, "Invalid provenance"),
    ({"group_id": "bad group"}, "Invalid scenario group"),
    ({"text": "!!!"}, "Blank, duplicate or reused"),
    ({"additional_column": ""}, "Malformed"),
])
def test_dataset_annotation_contract(bad, message):
    with pytest.raises(ValueError, match=message):
        ev.validate_rows([row(**bad)], KB, set(), split=False)


def test_duplicates_development_overlap_and_group_leakage():
    with pytest.raises(ValueError, match="duplicate query ID"):
        ev.validate_rows([row(), row(text="different wording")], KB, set(), split=False)
    with pytest.raises(ValueError, match="duplicate or reused"):
        ev.validate_rows([row(), row(2, text="FICTIONAL invoice topic 1!")], KB, set(), split=False)
    # Hashes store normalized fingerprints, never development text.
    with pytest.raises(ValueError, match="reused"):
        ev.validate_rows([row()], KB, {ev.text_fingerprint("fictional invoice topic 1")}, split=False)
    with pytest.raises(ValueError, match="crosses splits"):
        ev.validate_rows([row(split="validation"), row(2, group_id="group-topic-1", split="test")],
                         KB, set(), split=True)


def test_grouped_split_and_serialization_are_deterministic(tmp_path):
    rows = [row(), row(2, group_id="group-topic-1"), row(3), row(4)]
    split = ev.split_rows(rows)
    assert split == ev.split_rows(list(reversed(rows)))
    assert split[0]["split"] == split[1]["split"]
    assert Counter(r["split"] for r in split) == {"validation": 2, "test": 2}
    csv = tmp_path / "frozen.csv"
    out = csv_bytes(split, ev.FIELDS)
    ev.seal_outputs({csv: out})
    assert ev.load_rows(csv) == split and csv.read_bytes() == out
    ev.seal_outputs({csv: out})
    with pytest.raises(ValueError, match="Refusing to replace"):
        ev.seal_outputs({csv: b"updated"})


def test_fraction_denominators_and_incorrect_answer_counts():
    summary = ev.count_metrics(Counter(correct_match=3, wrong_faq=1, correct_abstention=2,
                                       over_abstention=1, unsafe_acceptance=1))
    assert summary["counts"] == {"N": 8, "S": 5, "U": 3, "A": 5, "C": 3, "W": 1, "F": 1}
    assert summary["incorrect_accepted_answers"] == 2
    expected = {
        "correct_supported_retrieval": (3, 5), "accepted_answer_precision": (3, 5),
        "overall_answer_coverage": (5, 8), "supported_answer_coverage": (4, 5),
        "fallback_recall": (2, 3), "unsafe_acceptance_rate": (1, 3), "wrong_faq_rate": (1, 5),
        "supported_over_abstention": (1, 5), "overall_decision_correctness": (5, 8),
    }
    for name, (num, den) in expected.items():
        assert summary["metrics"][name] == {"numerator": num, "denominator": den, "value": num / den}
    for metric in ev.count_metrics(Counter())["metrics"].values():
        assert metric == {"numerator": 0, "denominator": 0, "value": None}


@pytest.mark.parametrize(("action", "status", "candidate", "expected"), [
    ("match", "matched", "faq-001", "correct_match"),
    ("match", "matched", "faq-002", "wrong_faq"),
    ("abstain", "matched", "faq-001", "unsafe_acceptance"),
    ("abstain", "unverified", "faq-001", "correct_abstention"),
    ("match", "low_match", "faq-001", "over_abstention"),
])
def test_outcome_buckets(action, status, candidate, expected):
    assert ev.outcome(row(expected_action=action), {"status": status, "faq_id": candidate}) == expected


def test_contract_flags_answers_on_abstention_and_source_mismatch():
    match = {"status": "matched", "faq_id": "faq-001", "answer": KB["faq-001"]["answer"],
             "source_url": KB["faq-001"]["source_url"], "score": 0.75}
    assert ev.contract_violations(match, KB) == []
    assert ev.contract_violations(match | {"status": "low_match"}, KB) == ["answer_or_source_on_abstention"]
    assert ev.contract_violations(match | {"source_url": None}, KB) == ["source_url_mismatch_or_empty"]
    assert ev.contract_violations(match | {"score": float("nan")}, KB) == ["invalid_score"]
    assert ev.contract_violations(
        {"status": "no_match", "faq_id": None, "answer": None, "score": None, "source_url": None}, KB,
    ) == []


def option(c, w, f, similarity, margin):
    return {
        "counts": {"S": 24, "U": 24, "A": c + w + f, "C": c, "W": w, "F": f},
        "settings": asdict(RetrievalSettings(similarity, margin, 90)),
    }


def test_selection_uses_reliability_and_deterministic_ties():
    best = option(8, 0, 0, 0.4, 0.1)
    items = [option(11, 0, 3, 0.25, 0.03), option(8, 0, 0, 0.35, 0.1), best]
    assert ev.choose_config(items) == ev.choose_config(items[::-1]) == (best, "criteria_met")
    conservative = option(5, 0, 0, 0.3, 0.1)
    assert ev.choose_config([option(5, 0, 1, 0.2, 0.1), conservative]) == (
        conservative, "coverage_floor_not_met",
    )
    with pytest.raises(ValueError, match="No candidate"):
        ev.choose_config([option(0, 0, 0, 0.35, 0.08)])


def test_evaluation_uses_fixed_date_and_checks_aggregate_agreement(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "canonical", lambda root: KB)
    observed = []

    class Engine:
        def retrieve(self, text, intent):
            result = {"status": "matched", "score": 0.8, "faq_id": "faq-001",
                      "answer": KB["faq-001"]["answer"], "source_url": KB["faq-001"]["source_url"]}
            return result

    def load(**kwargs):
        observed.append((kwargs["clock"](), kwargs["settings"]))
        return Engine()

    monkeypatch.setattr(FAQRetriever, "load", staticmethod(load))
    cases = [row(), row(2, expected_action="abstain", expected_faq_id="", case_type="personalized")]
    settings = RetrievalSettings()
    first, details = ev.evaluate(tmp_path, cases, settings)
    assert (first, details) == ev.evaluate(tmp_path, cases, settings)
    assert observed == [(ev.REFERENCE_DATE, settings)] * 2
    assert first["counts"]["A"] == first["statuses"]["matched"] == 2
    assert first["decision_matrix"]["abstain"]["match"] == first["counts"]["F"] == 1
    assert first["by_case"]["personalized"]["counts"]["F"] == 1
    assert first["contract_violations"]["affected_queries"] == 0
    assert all("answer" not in detail and "text" not in detail for detail in details)


def test_freeze_verifies_default_application_and_changed_artifacts(monkeypatch, tmp_path):
    settings = RetrievalSettings()
    assert signature(FAQRetriever.load).parameters["settings"].default == settings
    baseline = {
        "files": {"test.csv": "fixture fingerprint"}, "kb_snapshot": {},
        "phase2_retriever_sha256": "fixture old blob", "retriever_code_excluding_defaults_sha256": "fixture logic",
        "grid": {},
    }
    monkeypatch.setattr(ev, "load_dataset_manifest", lambda root: baseline)
    manifest = tmp_path / ev.PHASE / "dataset_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"fixture manifest")
    candidate = option(8, 0, 0, settings.min_similarity, settings.min_margin)
    ev.seal_outputs({
        tmp_path / "src/faq_retrieval.py": b"fictional retriever",
        tmp_path / "src/evaluate_faq.py": b"fictional evaluator",
        tmp_path / ev.VALIDATION: json_bytes({
            "selected": candidate, "selection_status": "criteria_met", "grid": [candidate],
            "dataset_manifest_sha256": ev.file_hash(manifest),
        }),
    })
    frozen = ev.freeze(tmp_path)
    assert ev.verify_freeze(tmp_path)[0] == frozen
    monkeypatch.setattr(ev, "RetrievalSettings", lambda: settings.__class__(0.7, 0.2, 90))
    with pytest.raises(ValueError, match="application defaults"):
        ev.verify_freeze(tmp_path)
    (tmp_path / "src/faq_retrieval.py").write_bytes(b"changed content")
    with pytest.raises(ValueError, match="Changed frozen artifact"):
        ev.verify_freeze(tmp_path)
