"""Verify the Phase 3 experiment and score its frozen held-out partitions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch

from .data_preparation import FALLBACK_FIELDS, INTENT_FIELDS, LABELS, ROOT, Row, digest, json_bytes, read_csv
from .inference import IntentPredictor
from .intent_classifier import (
    BASELINE_FILE, HEAD_FILE, LABEL_FILE, LABEL_MAPPING, MODEL_ID, MODEL_METADATA, MODEL_REVISION,
    SNAPSHOT_FILES, THRESHOLD_FILE, TRAINING_CONFIG, file_sha256, pretrained_snapshot,
)
from .intent_validation import classification_metrics, fallback_metrics
from .train_intent import read_json, verified_training_data


APPROVED_COMMIT = "7fdc20e09ee682d7becd3b1855ee38a7d6ad205c"
PHASE3_REPORT_SHA256 = "17205646f1d55b4e7f9b38413ec1a8b698adb961b57db4bd33022fb4479fc997"
SELECTED_MODEL = "distilbert"
THRESHOLDS = {"baseline": 0.25, "distilbert": 0.30}
ARTIFACTS = (BASELINE_FILE, HEAD_FILE, LABEL_FILE, TRAINING_CONFIG, THRESHOLD_FILE)
METRICS_DIR = Path("reports/metrics")
FREEZE_FILE = METRICS_DIR / "intent_experiment_freeze.json"
TEST_METRICS = METRICS_DIR / "intent_test.json"
PRIVATE_ERRORS = Path("data/private/phase4/intent_error_analysis.json")
MODEL_PATH = Path("model/intent")
PHASE2_AUDIT = Path("data/private/phase2")


@dataclass(frozen=True)
class Experiment:
    """Verified configuration and aggregate training context."""

    approved: dict
    freeze: dict
    majority_label: int


def verified_artifact_hashes(directory: Path, approved: dict) -> dict[str, str]:
    """Verify the exact serialized artifacts and the validation-selected settings."""
    metadata = approved["model_metadata"]
    expected = dict(metadata["artifact_sha256"])
    if set(expected) != set(ARTIFACTS):
        raise ValueError("The approved artifact manifest is incomplete")
    expected[MODEL_METADATA] = digest(json_bytes(metadata))
    if {name: file_sha256(directory / name) for name in expected} != expected:
        raise ValueError("Local model artifacts differ from the approved Phase 3 hashes")
    selection = {"model": SELECTED_MODEL, "threshold": THRESHOLDS[SELECTED_MODEL]}
    if (
        approved["model_selection"] != selection
        or metadata["selected_model"] != SELECTED_MODEL
        or read_json(directory / THRESHOLD_FILE) != {**selection, "by_model": THRESHOLDS}
        or any(approved["models"][name]["threshold_selection"]["threshold"] != value
               for name, value in THRESHOLDS.items())
    ):
        raise ValueError("Model selection or thresholds differ from Phase 3")
    if read_json(directory / LABEL_FILE) != LABEL_MAPPING or approved["labels"] != LABEL_MAPPING:
        raise ValueError("The artifact labels differ from the frozen label order")
    if read_json(directory / TRAINING_CONFIG) != approved["configuration"]:
        raise ValueError("The saved training configuration differs from Phase 3")
    return expected


def verify_experiment(root: Path = ROOT) -> Experiment:
    """Verify the authoritative report, datasets, model artifacts and external encoder."""
    approved = read_json(root / METRICS_DIR / "intent_validation.json")
    if digest(json_bytes(approved)) != PHASE3_REPORT_SHA256:
        raise ValueError("The validation report differs from the approved Phase 3 commit")
    artifacts = verified_artifact_hashes(root / MODEL_PATH, approved)
    config = approved["configuration"]
    sealed = config["phase2"]
    data = verified_training_data(sealed, root / "data/processed",
                                  root / "data/raw/local/phase2/frozen_splits.json",
                                  root / PHASE2_AUDIT, root / METRICS_DIR / "data_preparation.json")
    metadata = approved["model_metadata"]
    snapshot = pretrained_snapshot(config["transformer"]["model_id"], config["transformer"]["revision"])
    if (
        metadata["encoder_model_id"] != MODEL_ID
        or metadata["encoder_revision"] != MODEL_REVISION
        or metadata["tokenizer_revision"] != MODEL_REVISION
        or snapshot.name != MODEL_REVISION
        or {name: file_sha256(snapshot / name) for name in SNAPSHOT_FILES} != metadata["snapshot_sha256"]
    ):
        raise ValueError("The local pretrained snapshot differs from the approved snapshot")
    counts = Counter(data.train.labels)
    majority = max(range(len(LABELS)), key=counts.get)
    freeze = {
        "approved_commit": APPROVED_COMMIT, "validation_report_sha256": PHASE3_REPORT_SHA256,
        "datasets": sealed["datasets"], "group_assignments_sha256": sealed["split_sha256"],
        "labels": LABEL_MAPPING, "selected_model": SELECTED_MODEL, "selection_basis": "Phase 3 validation macro F1",
        "thresholds": THRESHOLDS, "training_configuration": config, "artifact_sha256": artifacts,
        "encoder": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "tokenizer_revision": MODEL_REVISION,
                    "file_sha256": metadata["snapshot_sha256"]},
        "package_versions": metadata["package_versions"],
        "test_policy": "Fixed models, thresholds and splits; no fitting or selection on held-out examples.",
    }
    return Experiment(approved, freeze, majority)


def write_freeze(root: Path, experiment: Experiment) -> None:
    """Create a freeze before prediction or verify an existing freeze verbatim."""
    path = root / FREEZE_FILE
    if path.exists():
        if read_json(path) != experiment.freeze:
            raise ValueError("Existing experiment freeze differs from the approved experiment")
    else:
        with path.open("xb") as handle:
            handle.write(json_bytes(experiment.freeze))


def evaluation_rows(processed: Path, split: str = "test") -> tuple[list[Row], list[Row]]:
    """Return held-out rows by default, or validation rows for error analysis."""
    if split not in {"test", "validation"}:
        raise ValueError("Evaluation cannot select the training split")
    return (
        [row for row in read_csv(processed / "intent_dataset.csv", INTENT_FIELDS) if row["split"] == split],
        [row for row in read_csv(processed / "fallback_evaluation.csv", FALLBACK_FIELDS) if row["split"] == split],
    )


def score_rows(predictor: IntentPredictor, rows: list[Row]) -> tuple[NDArray, list[dict]]:
    """Score rows and confirm strict scores agree with the application decision."""
    distributions = []
    details = []
    for row in rows:
        scores = predictor.class_scores(row["text"])
        index = int(scores.argmax())
        score = float(scores[index])
        actual = predictor.predict_intent(row["text"])
        if (
            actual["intent"] != LABELS[index]
            or actual["score"] is None
            or not np.isclose(actual["score"], score, atol=1e-7, rtol=0)
            or actual["recommend_fallback"] != (score < predictor.threshold)
        ):
            raise ValueError(f"Evaluation and application inference disagree for {row['query_id']}")
        distributions.append(scores)
        details.append({**row, "predicted_intent": LABELS[index], "score": score,
                        "recommend_fallback": actual["recommend_fallback"],
                        "correct": LABELS[index] == row["intent"] if "intent" in row else None})
    return np.stack(distributions), details


def held_out_metrics(intent: list[Row], fallback: list[Row], scores: NDArray,
                     outside_scores: NDArray, threshold: float) -> dict:
    """Report fixed-label test metrics and fallback at the frozen cutoff."""
    expected = [LABEL_MAPPING[row["intent"]] for row in intent]
    predicted = scores.argmax(axis=1)
    result = classification_metrics(expected, predicted)
    correct = int((predicted == np.asarray(expected)).sum())
    routing = fallback_metrics(scores, expected, outside_scores, [row["case_type"] for row in fallback], threshold)
    routing.pop("objective")
    inside = routing["in_scope"]
    inside["incorrect_and_accepted"] = inside["accepted"] - inside["correct_and_accepted"]
    return {"classification": {**result, "correct": correct, "incorrect": len(intent) - correct},
            "fallback": routing}


def support_summary(intent: list[Row], fallback: list[Row]) -> dict:
    """Report row and independent group counts by fixed label and fallback type."""
    def support(rows: list[Row]) -> dict:
        return {"rows": len(rows), "groups": len({row["group_id"] for row in rows})}

    return {
        "intent": {**support(intent), "by_label": {
            label: support([row for row in intent if row["intent"] == label]) for label in LABELS}},
        "fallback": {**support(fallback), "by_case_type": {
            case: support([row for row in fallback if row["case_type"] == case])
            for case in ("ambiguous", "out_of_scope")}},
    }


def evaluate(root: Path = ROOT) -> dict:
    """Evaluate both approved artifacts without fitting or changing any input."""
    experiment = verify_experiment(root)
    if read_json(root / FREEZE_FILE) != experiment.freeze:
        raise ValueError("Experiment freeze does not match the verified Phase 3 artifacts")
    torch.set_num_threads(experiment.freeze["training_configuration"]["cpu_threads"])
    predictors = {name: IntentPredictor.load(root / MODEL_PATH, model_kind=name) for name in THRESHOLDS}
    if any(predictor.threshold != THRESHOLDS[name] for name, predictor in predictors.items()):
        raise ValueError("A reloaded classifier has a different cutoff")
    test_intent, test_fallback = evaluation_rows(root / "data/processed")
    val_intent, val_fallback = evaluation_rows(root / "data/processed", "validation")
    if (len(test_intent), len(test_fallback)) != (20, 12):
        raise ValueError("Held-out row counts differ from the approved counts")
    models, private = {}, {}
    for name, predictor in predictors.items():
        scores, intent_details = score_rows(predictor, test_intent)
        outside_scores, fallback_details = score_rows(predictor, test_fallback)
        models[name] = held_out_metrics(test_intent, test_fallback, scores, outside_scores, THRESHOLDS[name])
        models[name]["phase3_validation"] = {
            key: experiment.approved["models"][name]["validation"][key] for key in
            ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        }
        _, val_details = score_rows(predictor, val_intent)
        _, val_outside_details = score_rows(predictor, val_fallback)
        private[name] = {"test": {"intent": intent_details, "fallback": fallback_details},
                         "validation": {"intent": val_details, "fallback": val_outside_details}}

    majority = experiment.majority_label
    expected = [LABEL_MAPPING[row["intent"]] for row in test_intent]
    reference = classification_metrics(expected, [majority] * len(expected))
    summary = {
        "experiment_freeze_sha256": digest(json_bytes(experiment.freeze)),
        "approved_commit": APPROVED_COMMIT, "label_order": list(LABELS),
        "selected_model": SELECTED_MODEL, "thresholds": THRESHOLDS,
        "support": support_summary(test_intent, test_fallback), "models": models,
        "training_majority_reference": {"label": LABELS[majority], "accuracy": reference["accuracy"],
                                        "macro_f1": reference["macro_f1"]},
    }
    private_path = root / PRIVATE_ERRORS
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_bytes(json_bytes(private))
    (root / TEST_METRICS).write_bytes(json_bytes(summary))
    return summary


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("verify", "freeze", "evaluate"))
    args = cli.parse_args()
    try:
        if args.command in {"verify", "freeze"}:
            experiment = verify_experiment()
            if args.command == "freeze":
                write_freeze(ROOT, experiment)
            elif (ROOT / FREEZE_FILE).exists() and read_json(ROOT / FREEZE_FILE) != experiment.freeze:
                raise ValueError("Experiment freeze differs from the verified Phase 3 artifacts")
            print(f"Approved Phase 3 experiment verified: {digest(json_bytes(experiment.freeze))}")
        else:
            result = evaluate()
            for name, metrics in result["models"].items():
                print(f"{name}: held-out macro F1 {metrics['classification']['macro_f1']:.4f}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        cli.exit(1, f"Intent evaluation blocked: {exc}\n")


if __name__ == "__main__":
    main()
