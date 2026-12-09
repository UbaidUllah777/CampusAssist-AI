"""Fictional tests of frozen evaluation aggregation and output boundaries."""
import json
from zipfile import ZipFile

import pytest

from src import evaluate_distress as evaluation
from src.verify_distress_handover import MANIFEST, restore_archive


def example(query, truth, label, keyword, combined, urgent=False):
    return {
        "query_id": query, "group_id": f"g-{query}", "distress_label": truth, "text": "Fictional private example",
        "category": "indirect", "split": "challenge", "example_origin": "synthetic",
        "baseline_label": truth, "distilbert_label": label, "keyword_only": keyword, "combined": combined,
        "urgent_support": urgent, "unavailable_reason": "token_limit" if label is None else None,
    }


@pytest.fixture
def partition():
    return [
        example("a", 1, 0, 1, 1, True), example("b", 0, 0, 1, 1),
        example("c", 0, None, 0, 1), example("d", 1, None, 1, 1, True),
        example("e", 1, 0, 0, 0), example("f", 1, 1, 0, 1), example("g", 0, 0, 0, 0),
    ]


def test_only_original_test_rows_selected():
    rows = [{"split": split} for split in ("train", "validation", "test", "challenge", "test")]
    assert evaluation.original_holdout(rows) == [rows[2], rows[4]]


def test_partition_checks_synthetic_group_and_binary_support():
    rows = [example("aa", 0, 0, 0, 0), example("bb", 1, 1, 1, 1)]
    evaluation._check_partition(rows, "challenge", 2, 2)
    rows[1]["group_id"] = rows[0]["group_id"]
    with pytest.raises(ValueError, match="Unexpected frozen"):
        evaluation._check_partition(rows, "challenge", 2, 2)


def test_dataset_fingerprint_checks(tmp_path):
    file = tmp_path / "fictional.csv"
    file.write_bytes(b"preregistered")
    expected = {file.relative_to(tmp_path): evaluation.digest(file.read_bytes())}
    assert evaluation.check_inputs(tmp_path, expected)["fictional.csv"] == expected[file.relative_to(tmp_path)]
    file.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Unapproved input SHA-256"):
        evaluation.check_inputs(tmp_path, expected)


def test_model_metrics_are_conditional_and_combined_metrics_are_full(partition):
    result = evaluation.four_systems(partition)
    model, combined = result["distilbert"], result["combined"]
    assert model["score_coverage"] == {"scored": 5, "unscored": 2, "fraction": 5 / 7}
    assert model["support"] == [2, 3] and model["class_support"] == [3, 4]
    assert model["confusion_matrix"] == [[2, 0], [2, 1]]
    assert model["f2"] == pytest.approx(5 / 13)
    assert combined["metric_messages"] == 7
    assert combined["confusion_matrix"] == [[1, 2], [1, 3]]
    assert combined["false_positive_rate"] == pytest.approx(2 / 3)


def test_unavailable_and_no_predicted_positives_have_undefined_metrics():
    unavailable = evaluation.performance([example("a", 1, None, 0, 1)], "distilbert_label", model=True)
    assert unavailable["score_coverage"]["unscored"] == 1
    assert unavailable["accuracy"] is unavailable["precision"] is unavailable["recall"] is None
    assert unavailable["confusion_matrix"] == [[0, 0], [0, 0]]
    negative = evaluation.performance([example("a", 1, 0, 0, 0)], "distilbert_label", model=True)
    assert negative["precision"] is None and negative["recall"] == 0


def test_paired_overrides_and_fallback_are_distinct(partition):
    result = evaluation.contributions(partition)
    assert (result["negative_overrides"], result["recovered_positives"], result["additional_false_positives"]) == (2, 1, 1)
    assert result["model_positive"] == 1 and result["model_negative"] == 4
    assert result["model_unavailable"] == result["unavailable_referrals_total"] == 2
    assert result["unavailable_fallback_without_keyword"] == result["unavailable_with_keyword"] == 1
    assert result["urgent_resource_activations"] == 2 and result["remaining_missed_positives"] == 1
    assert result["scoreable_paired"]["combined"]["metric_messages"] == 5


def test_predefined_challenge_subsets_include_empty_and_label_specific_cases(partition):
    partition[0]["text"] = "Fixture question?"
    partition[1]["category"] = "administration"
    subsets = evaluation.challenge_subsets(partition)
    assert list(subsets["positive_with_question_mark"]) == [partition[0]]
    assert list(subsets["negative_administrative_statement"]) == [partition[1]]
    assert not subsets["ordinary_frustration"]


def test_error_review_records_both_systems_and_never_counts_missing_as_negative(partition):
    cases = evaluation.error_cases({"challenge": partition})
    assert cases["a"]["observed_errors"] == {"distilbert": "false_negative"}
    assert cases["c"]["observed_errors"] == {"combined": "false_positive"}
    assert "d" not in cases
    notes = {key: {"hypothesis": "Possible contextual ambiguity.", "future_check": "Review matched examples."}
             for key in cases}
    assert set(json.loads(evaluation.error_payload({"challenge": partition}, notes))) == set(cases)
    notes.pop("a")
    with pytest.raises(ValueError, match="cover exactly"):
        evaluation.error_payload({"challenge": partition}, notes)


def test_seal_immutability_privacy_and_deterministic_verification(tmp_path, partition):
    (tmp_path / evaluation.EVAL).mkdir(parents=True)
    (tmp_path / evaluation.REPORT.parent).mkdir(parents=True)
    protocol = b"fixture protocol"
    (tmp_path / evaluation.PROTOCOL).write_bytes(protocol)
    predictions = {"original": partition, "challenge": partition}
    evaluation._seal_outputs(tmp_path, predictions, protocol)
    evaluation._seal_outputs(tmp_path, predictions, protocol)
    assert evaluation.verify_outputs(tmp_path) == predictions
    assert b"Fictional private example" not in (tmp_path / evaluation.REPORT).read_bytes()
    assert b"query_id" not in (tmp_path / evaluation.REPORT).read_bytes()
    assert b"Fictional private example" in (tmp_path / evaluation.PREDICTIONS).read_bytes()
    with pytest.raises(ValueError, match="Refusing to replace"):
        evaluation._seal_outputs(tmp_path, {**predictions, "original": list(reversed(partition))}, protocol)
    (tmp_path / evaluation.REPORT).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Unapproved input SHA-256"):
        evaluation.verify_outputs(tmp_path)


def test_an_attempt_blocks_an_unapproved_rerun(tmp_path):
    (tmp_path / evaluation.EVAL).mkdir(parents=True)
    (tmp_path / evaluation.ATTEMPT).write_text("failed fixture attempt", encoding="utf-8")
    with pytest.raises(ValueError, match="already attempted"):
        evaluation.evaluate(tmp_path)


def test_scoring_uses_public_decision_and_checks_direct_parity(monkeypatch):
    rows = [{**example("p", 1, 1, 0, 1), "text": "scored"},
            {**example("q", 0, None, 0, 1), "text": "unavailable"}]
    monkeypatch.setattr(evaluation, "baseline_scores", lambda model, texts: [.2, .8])
    monkeypatch.setattr(evaluation, "detect_distress", lambda text: {
        "label": 1 if text == "scored" else None, "score": .8 if text == "scored" else None,
        "keyword_match": False, "recommend_escalation": True,
    })
    monkeypatch.setattr(evaluation, "matches_support_phrase", lambda text: False)
    monkeypatch.setattr(evaluation, "get_urgent_support", lambda text: None)
    monkeypatch.setattr(evaluation, "unavailable_reason", lambda text: "token_limit")
    def direct(text):
        assert text == "scored"
        return .8
    monkeypatch.setattr(evaluation, "predict_positive_score", direct)
    results = evaluation.score_partition(rows, None)
    assert results[1]["distilbert_label"] is None and results[1]["combined"] == 1
    assert results[1]["unavailable_reason"] == "token_limit"
    monkeypatch.setattr(evaluation, "predict_positive_score", lambda text: .79)
    with pytest.raises(ValueError, match="CPU scores disagree"):
        evaluation.score_partition(rows, None)


def test_delivered_notebook_has_public_inputs_and_executed_outputs():
    notebook = json.loads((evaluation.ROOT / "notebooks/03_distress_detection.ipynb").read_bytes())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
    assert all(output["output_type"] != "error" for cell in cells for output in cell["outputs"])
    assert not any("evaluation_predictions.json" in "".join(cell["source"]) or "data/private" in "".join(cell["source"])
                   for cell in cells)


@pytest.mark.parametrize("name", ["../escape.txt", "/absolute.txt", "C:/escape.txt", "A\\escape.txt"])
def test_restore_rejects_unsafe_paths_even_if_listed(tmp_path, name):
    archive = tmp_path / "hostile.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(name, b"fixture")
        z.writestr(MANIFEST, b"{}")
    stage = tmp_path / "isolated"
    with pytest.raises(ValueError, match="Unsafe archive"):
        restore_archive(archive, stage, inventory=(name,))
    assert not stage.exists()


def test_restore_requires_exact_checksums_and_fresh_directory(tmp_path):
    archive = tmp_path / "fixture.zip"
    stage = tmp_path / "isolated"
    for checksum in ("wrong", evaluation.digest(b"fixture")):
        with ZipFile(archive, "w") as z:
            z.writestr("bundle/file.txt", b"fixture")
            z.writestr(MANIFEST, json.dumps({"bundle/file.txt": checksum}))
        if checksum == "wrong":
            with pytest.raises(ValueError, match="SHA-256 mismatch"):
                restore_archive(archive, stage, inventory=("bundle/file.txt",))
            assert not stage.exists()
    restore_archive(archive, stage, inventory=("bundle/file.txt",))
    assert (stage / "bundle/file.txt").read_bytes() == b"fixture"
    with pytest.raises(FileExistsError):
        restore_archive(archive, stage, inventory=("bundle/file.txt",))
