"""Phase 4 unit tests use fictional rows and inert local artifact fixtures."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from src import data_preparation as prep
from src import evaluate_intent as evaluation
from src.inference import IntentPredictor
from src.intent_classifier import (
    LABEL_FILE, LABEL_MAPPING, MODEL_METADATA, THRESHOLD_FILE, TRAINING_CONFIG,
)


def intent_row(index: int, split: str = "test", label: str | None = None) -> prep.Row:
    return {
        "query_id": f"intent-{index:03}", "group_id": f"scenario-{index:03}",
        "text": f"Fictional label exercise {index}", "intent": label or prep.LABELS[index % 6],
        "source_faq_id": "", "example_origin": "synthetic", "split": split,
    }


def fallback_row(index: int, split: str = "test") -> prep.Row:
    return {
        "query_id": f"fallback-{index:03}", "group_id": f"fallback-{index:03}",
        "text": f"Fictional scope exercise {index}", "case_type": "ambiguous" if index % 2 else "out_of_scope",
        "example_origin": "synthetic", "split": split,
    }


@pytest.fixture
def approved_fixture(tmp_path: Path) -> tuple[Path, dict]:
    directory = tmp_path / evaluation.MODEL_PATH
    directory.mkdir(parents=True)
    configuration = {"cpu_threads": 2, "phase2": {"datasets": {}, "split_sha256": "fixture"}}
    selection = {"model": "distilbert", "threshold": 0.30}
    artifacts = {
        LABEL_FILE: prep.json_bytes(LABEL_MAPPING),
        TRAINING_CONFIG: prep.json_bytes(configuration),
        THRESHOLD_FILE: prep.json_bytes({**selection, "by_model": evaluation.THRESHOLDS}),
    }
    artifacts.update({name: name.encode() for name in evaluation.ARTIFACTS if name not in artifacts})
    metadata = {"selected_model": "distilbert", "artifact_sha256": {
        name: prep.digest(body) for name, body in artifacts.items()
    }}
    for name, body in artifacts.items():
        (directory / name).write_bytes(body)
    (directory / MODEL_METADATA).write_bytes(prep.json_bytes(metadata))
    approved = {"model_metadata": metadata, "model_selection": selection, "configuration": configuration,
                "labels": LABEL_MAPPING, "models": {
                    name: {"threshold_selection": {"threshold": value}}
                    for name, value in evaluation.THRESHOLDS.items()
                }}
    return tmp_path, approved


def test_evaluation_rows_returns_only_requested_partition(tmp_path):
    split_names = ("train", "validation", "test")
    (tmp_path / "intent_dataset.csv").write_bytes(prep.csv_bytes(
        [intent_row(index, split) for index, split in enumerate(split_names, 1)], prep.INTENT_FIELDS))
    (tmp_path / "fallback_evaluation.csv").write_bytes(prep.csv_bytes(
        [fallback_row(index, split) for index, split in enumerate(split_names[1:], 1)], prep.FALLBACK_FIELDS))
    intent, fallback = evaluation.evaluation_rows(tmp_path)
    assert [row["query_id"] for row in intent] == ["intent-003"]
    assert [row["query_id"] for row in fallback] == ["fallback-002"]
    assert all(row["split"] == "validation" for rows in evaluation.evaluation_rows(tmp_path, "validation")
               for row in rows)
    with pytest.raises(ValueError, match="training split"):
        evaluation.evaluation_rows(tmp_path, "train")


def test_fixed_metrics_include_all_labels_and_rejected_queries():
    intent = [intent_row(1, label=prep.LABELS[0]), intent_row(2, label=prep.LABELS[4]),
              intent_row(3, label=prep.LABELS[4])]
    fallback = [fallback_row(1), fallback_row(2)]
    scores = np.array([[0.75, .05, .05, .05, .05, .05], [0.70, .06, .06, .06, .06, .06],
                       np.full(6, 1 / 6)])
    outside = np.array([[.8, .04, .04, .04, .04, .04], np.full(6, 1 / 6)])
    measured = evaluation.held_out_metrics(intent, fallback, scores, outside, 0.30)
    classes, routing = measured["classification"], measured["fallback"]
    assert tuple(classes["per_class"]) == prep.LABELS
    assert classes["correct"] == 1 and classes["incorrect"] == 2
    assert classes["accuracy"] == pytest.approx(1 / 3)
    assert classes["per_class"][prep.LABELS[4]]["support"] == 2
    assert np.asarray(classes["confusion_matrix"]).shape == (6, 6)
    assert classes["confusion_matrix"][4][0] == 2
    assert routing["in_scope"]["incorrect_and_accepted"] == 1
    assert routing["in_scope"]["accuracy_among_accepted"] == 0.5
    assert routing["by_case_type"]["ambiguous"]["accepted"] == 1
    assert routing["by_case_type"]["out_of_scope"]["rejected"] == 1
    assert evaluation.held_out_metrics(intent, fallback, scores, outside, 1.0)[
        "fallback"]["in_scope"]["accuracy_among_accepted"] is None
    intent[2]["group_id"] = intent[1]["group_id"]
    assert evaluation.support_summary(intent, fallback)["intent"]["by_label"][prep.LABELS[4]] == {
        "rows": 2, "groups": 1,
    }


def test_missing_and_changed_artifacts_are_blocked(approved_fixture):
    root, approved = approved_fixture
    path = root / evaluation.MODEL_PATH
    assert len(evaluation.verified_artifact_hashes(path, approved)) == 6
    (path / evaluation.HEAD_FILE).write_bytes(b"different head")
    with pytest.raises(ValueError, match="approved Phase 3 hashes"):
        evaluation.verified_artifact_hashes(path, approved)
    (path / evaluation.HEAD_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        evaluation.verified_artifact_hashes(path, approved)


@pytest.mark.parametrize(("field", "value"), [("model", "baseline"), ("threshold", 0.40)])
def test_cutoffs_and_selected_model_cannot_change(approved_fixture, field, value):
    root, approved = approved_fixture
    approved["model_selection"][field] = value
    with pytest.raises(ValueError, match="selection or thresholds"):
        evaluation.verified_artifact_hashes(root / evaluation.MODEL_PATH, approved)


def test_frozen_csv_hash_matches_approved_report_before_snapshot(approved_fixture, monkeypatch):
    root, approved = approved_fixture
    processed = root / "data/processed"
    processed.mkdir(parents=True)
    for name in ("faq_seed.csv", "intent_dataset.csv", "fallback_evaluation.csv"):
        (processed / name).write_bytes(b"updated CSV")
        approved["configuration"]["phase2"]["datasets"][name] = prep.digest(b"approved CSV")
    config_path = root / evaluation.MODEL_PATH / TRAINING_CONFIG
    config_path.write_bytes(prep.json_bytes(approved["configuration"]))
    approved["model_metadata"]["artifact_sha256"][TRAINING_CONFIG] = prep.digest(config_path.read_bytes())
    (root / evaluation.MODEL_PATH / MODEL_METADATA).write_bytes(prep.json_bytes(approved["model_metadata"]))
    metrics = root / evaluation.METRICS_DIR
    metrics.mkdir(parents=True)
    (metrics / "intent_validation.json").write_bytes(prep.json_bytes(approved))
    (metrics / "data_preparation.json").write_bytes(b"{}")
    frozen_path = root / "data/raw/local/phase2/frozen_splits.json"
    frozen_path.parent.mkdir(parents=True)
    frozen_path.write_bytes(b"{}")
    monkeypatch.setattr(evaluation, "PHASE3_REPORT_SHA256", prep.digest(prep.json_bytes(approved)))
    monkeypatch.setattr(evaluation, "pretrained_snapshot", lambda *_: pytest.fail("Snapshot loader ran"))
    with pytest.raises(ValueError, match="CSV checksums"):
        evaluation.verify_experiment(root)


def test_freeze_refuses_to_overwrite_existing_selection(tmp_path):
    path = tmp_path / evaluation.FREEZE_FILE
    path.parent.mkdir(parents=True)
    experiment = evaluation.Experiment({}, {"selected_model": "distilbert"}, 0)
    evaluation.write_freeze(tmp_path, experiment)
    evaluation.write_freeze(tmp_path, experiment)
    with pytest.raises(ValueError, match="Existing experiment freeze"):
        evaluation.write_freeze(tmp_path, replace(experiment, freeze={"selected_model": "baseline"}))


def test_public_inference_and_strict_score_path_agree(monkeypatch):
    predictor = IntentPredictor(lambda text: np.array([0.5, .1, .1, .1, .1, .1]), .30)
    monkeypatch.setattr(evaluation, "LABELS", prep.LABELS)
    from src import inference
    monkeypatch.setattr(inference, "_predictor", lambda: predictor)
    row = intent_row(1)
    _, details = evaluation.score_rows(predictor, [row])
    public = inference.predict_intent(row["text"])
    assert details[0]["score"] == public["score"]
    assert details[0]["predicted_intent"] == public["intent"]
    assert details[0]["recommend_fallback"] == public["recommend_fallback"]
    with pytest.raises(ValueError, match="requires nonblank"):
        predictor.class_scores(" ")


def mock_experiment(root: Path, monkeypatch) -> None:
    path = root / evaluation.FREEZE_FILE
    path.parent.mkdir(parents=True)
    freeze = {"training_configuration": {"cpu_threads": 2}}
    path.write_bytes(prep.json_bytes(freeze))
    metric_names = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
    approved = {"models": {name: {"validation": dict.fromkeys(metric_names, 0.5)}
                           for name in evaluation.THRESHOLDS}}
    monkeypatch.setattr(evaluation, "verify_experiment", lambda _: evaluation.Experiment(approved, freeze, 0))
    monkeypatch.setattr(evaluation.torch, "set_num_threads", lambda _: None)


def test_evaluation_uses_two_approved_models_without_fitting(tmp_path, monkeypatch):
    mock_experiment(tmp_path, monkeypatch)
    loaded = []
    monkeypatch.setattr(Pipeline, "fit", lambda *_: pytest.fail("Evaluation tried to fit a model"))
    monkeypatch.setattr(evaluation.torch.optim, "AdamW", lambda *_: pytest.fail("Evaluation tried to optimize"))
    monkeypatch.setattr(IntentPredictor, "load", lambda _, model_kind: loaded.append(model_kind) or IntentPredictor(
        lambda text: np.array([.5, .1, .1, .1, .1, .1]), evaluation.THRESHOLDS[model_kind]))
    monkeypatch.setattr(evaluation, "evaluation_rows", lambda _, split="test": (
        [intent_row(i, split) for i in range(1, 21)],
        [fallback_row(i, split) for i in range(1, 13)]))
    summary = evaluation.evaluate(tmp_path)
    assert loaded == ["baseline", "distilbert"]
    assert summary["selected_model"] == "distilbert" and summary["thresholds"] == evaluation.THRESHOLDS
    assert summary["support"]["intent"]["rows"] == 20 and summary["support"]["fallback"]["rows"] == 12
    assert json.loads((tmp_path / evaluation.TEST_METRICS).read_bytes()) == summary
    assert "Fictional label exercise" in (tmp_path / evaluation.PRIVATE_ERRORS).read_text(encoding="utf-8")
    assert "Fictional label exercise" not in (tmp_path / evaluation.TEST_METRICS).read_text(encoding="utf-8")


def test_incompatible_model_blocks_scoring_both_models(tmp_path, monkeypatch):
    mock_experiment(tmp_path, monkeypatch)
    def load(_, model_kind):
        if model_kind == "distilbert":
            raise ValueError("Incompatible runtime")
        return IntentPredictor(lambda _: pytest.fail("A row was scored before both models loaded"), .25)

    monkeypatch.setattr(IntentPredictor, "load", load)
    monkeypatch.setattr(evaluation, "evaluation_rows", lambda *_: pytest.fail("Scoring started"))
    with pytest.raises(ValueError, match="Incompatible runtime"):
        evaluation.evaluate(tmp_path)
