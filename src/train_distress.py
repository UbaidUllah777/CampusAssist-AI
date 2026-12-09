"""Preregister, train and verify the two Phase 2 distress models on CPU."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from time import perf_counter

import joblib
import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.metrics import log_loss
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from .distress_challenge import CHALLENGE_FREEZE, WORK, verify_challenge, write_once
from .distress_classifier import (
    FrozenDistressEncoder, GATE, LABEL_ORDER, PREPROCESSING, QUESTION_MARKS, THRESHOLDS, TRAINING,
    baseline_pipeline, baseline_scores, clean_text, metrics, positive_scores, select_configuration,
    threshold_labels,
)
from .distress_data_preparation import DATASET, FREEZE, PRIVATE, ROOT, digest, json_bytes, read_dataset, rebuild
from .intent_classifier import MODEL_ID, MODEL_REVISION, file_sha256, load_pretrained, pretrained_snapshot
from .intent_classifier import token_length_summary

OUTPUT = Path("model/distress/phase2")
REGISTRATION = WORK / "preregistration.json"
PROTECTED_DATASET_SHA = "4caadc29110c40950d100a5895eadff0ed92abb0c4a85d624c74c3702691fff3"
PROTECTED_SPLITS_SHA = "cadb85c49cf916b13d22da0611cb1629a795c88fe87ce2efd7f39e52b29f7485"
ARTIFACTS = ("tfidf_logreg.joblib", "distilbert_head.safetensors", "validation.json", "preregistration.json")
PROGRAMS = ("distress_classifier.py", "distress_challenge.py", "train_distress.py")
PACKAGES = ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "scikit-learn",
            "numpy", "scipy", "joblib")
MODEL_FREEZE = "experiment_freeze.json"


@dataclass(frozen=True)
class Partition:
    texts: tuple[str, ...]
    labels: tuple[int, ...]


def development_partitions(rows: list[dict]) -> dict[str, Partition]:
    result = {}
    for split in ("train", "validation"):
        part = [row for row in rows if row["split"] == split]
        texts = tuple(row["text"] for row in part)
        labels = tuple(row["distress_label"] for row in part)
        if set(labels) != set(LABEL_ORDER):
            raise ValueError(f"{split} requires both binary labels")
        result[split] = Partition(texts, labels)
    return result


def checked_data(root: Path) -> tuple[dict[str, Partition], dict]:
    rebuild(root, verify=True)
    dataset_sha = file_sha256(root / DATASET)
    split_sha = file_sha256(root / PRIVATE / "split_assignments.json")
    if (dataset_sha, split_sha) != (PROTECTED_DATASET_SHA, PROTECTED_SPLITS_SHA):
        raise ValueError("Unexpected Phase 1 dataset or split hashes")
    challenge = verify_challenge(root)
    return development_partitions(read_dataset(root / DATASET)), {
        "dataset_sha256": dataset_sha, "split_assignments_sha256": split_sha,
        "dataset_freeze_sha256": file_sha256(root / FREEZE),
        "challenge_dataset_sha256": challenge["files"]["challenge_dataset.csv"],
        "challenge_freeze_sha256": file_sha256(root / CHALLENGE_FREEZE),
    }


def runtime() -> dict:
    return {"python": platform.python_version(), "platform": platform.system(), "machine": platform.machine(),
            "packages": {name: version(name) for name in PACKAGES}}


def snapshot_record(root: Path) -> tuple[Path, dict]:
    expected = json.loads((root / "reports/metrics/intent_experiment_freeze.json").read_bytes())["encoder"]
    snapshot = pretrained_snapshot(MODEL_ID, MODEL_REVISION)
    checksums = {name: file_sha256(snapshot / name) for name in expected["file_sha256"]}
    if (expected["model_id"], expected["revision"], expected["tokenizer_revision"], expected["file_sha256"]) != (
        MODEL_ID, MODEL_REVISION, MODEL_REVISION, checksums
    ):
        raise ValueError("Approved pretrained snapshot integrity mismatch")
    return snapshot, {"model_id": MODEL_ID, "revision": MODEL_REVISION, "file_sha256": checksums}


def program_hashes(root: Path) -> dict:
    return {name: digest((root / "src" / name).read_text(encoding="utf-8-sig").encode("utf-8"))
            for name in PROGRAMS}


def length_audit(data: dict[str, Partition], tokenizer) -> tuple[int, dict]:
    cleaned = {split: [clean_text(text) for text in part.texts] for split, part in data.items()}
    observed = max(token_length_summary(tokenizer, texts, 64)["max"] for texts in cleaned.values())
    cap = max(16, min(64, ((observed + 7) // 8) * 8))
    return cap, {split: token_length_summary(tokenizer, texts, cap) for split, texts in cleaned.items()}


def preregister(root: Path = ROOT) -> dict:
    data, hashes = checked_data(root)
    snapshot, encoder = snapshot_record(root)
    _, tokenizer = load_pretrained(snapshot)
    cap, lengths = length_audit(data, tokenizer)
    record = {
        "schema_version": 1, "hashes": hashes, "program_sha256_normalized": program_hashes(root),
        "environment": runtime(), "device": "cpu", "deterministic_torch": True,
        "preprocessing": PREPROCESSING, "label_order": list(LABEL_ORDER),
        "architectures": TRAINING, "encoder_snapshot": encoder, "max_sequence_length": cap,
        "token_lengths_train_validation": lengths,
        "sequence_length_rule": "Round maximum untruncated length including special tokens up to eight; bound at 16 and 64.",
        "early_stopping": "At 0.50 maximize validation macro F1, then minimize validation cross-entropy, then prefer earliest epoch.",
        "threshold_rule": "Assign label 1 if positive-class probability is greater than or equal to threshold.",
        "threshold_grid": list(THRESHOLDS), "validation_gate": GATE,
        "selection_order": [
            "Exclude validation predictions that are all one class.", "Prefer candidates passing both targets.",
            "Maximize validation positive F2, macro F1, recall and specificity in that order.",
            "Prefer threshold nearest 0.50, then higher threshold, then DistilBERT.",
            "If neither model has a nondegenerate candidate, select no model.",
        ],
        "scope": ["Fit on train only.", "Checkpoint, model and threshold selection use validation only.",
                  "Challenge and original held-out partitions are excluded from model scoring."],
        "challenge_protocol": "Separately authored synthetic set with balanced labels and question-mark presence. "
                              "Freeze before training; keep for milestone 4 only.",
        "punctuation_perturbation": "For each validation message replace all recognized question marks with spaces "
                                    "if present, otherwise append an ASCII question mark after trailing whitespace. "
                                    "Compare probabilities and labels at each model's validation operating point.",
    }
    write_once(root / REGISTRATION, json_bytes(record))
    return record


def check_preregistration(root: Path) -> tuple[dict[str, Partition], dict, Path]:
    record = json.loads((root / REGISTRATION).read_bytes())
    data, hashes = checked_data(root)
    snapshot, encoder = snapshot_record(root)
    if (record["hashes"] != hashes or record["encoder_snapshot"] != encoder
            or record["environment"] != runtime() or record["program_sha256_normalized"] != program_hashes(root)
            or record["architectures"] != TRAINING or record["preprocessing"] != PREPROCESSING
            or record["label_order"] != list(LABEL_ORDER) or record["threshold_grid"] != list(THRESHOLDS)
            or record["validation_gate"] != GATE):
        raise ValueError("Preregistration no longer matches inputs, code or runtime")
    return data, record, snapshot


def set_cpu_seed() -> None:
    random.seed(TRAINING["seed"])
    np.random.seed(TRAINING["seed"])
    torch.manual_seed(TRAINING["seed"])
    torch.set_num_threads(TRAINING["cpu_threads"])
    torch.use_deterministic_algorithms(True)


def encoder_digest(encoder: nn.Module) -> str:
    fingerprint = sha256()
    for name, tensor in encoder.state_dict().items():
        data = tensor.detach().cpu().contiguous().numpy()
        fingerprint.update(name.encode("utf-8"))
        fingerprint.update(memoryview(data).cast("B"))
    return fingerprint.hexdigest()


@torch.no_grad()
def evaluate_head(model: FrozenDistressEncoder, features: Tensor, labels: Tensor) -> tuple[float, np.ndarray]:
    model.eval()
    logits = model.head(features)
    return nn.functional.cross_entropy(logits, labels).item(), positive_scores(logits)


def fit_head(model: FrozenDistressEncoder, train: TensorDataset, validation: TensorDataset) -> tuple[list[dict], int]:
    config = TRAINING["distilbert"]
    batches = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(TRAINING["seed"]))
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    best_key = (-1.0, -float("inf"))
    best_state, best_epoch = {}, 0
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        for features, expected in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.head(features), expected)
            loss.backward()
            optimizer.step()
        train_loss, train_score = evaluate_head(model, *train.tensors)
        val_loss, val_score = evaluate_head(model, *validation.tensors)
        train_metrics = metrics(train.tensors[1].numpy(), threshold_labels(train_score, 0.5))
        val_metrics = metrics(validation.tensors[1].numpy(), threshold_labels(val_score, 0.5))
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "train_accuracy_at_0_50": train_metrics["accuracy"],
                        "validation_accuracy_at_0_50": val_metrics["accuracy"],
                        "validation_macro_f1_at_0_50": val_metrics["macro_f1"]})
        key = (val_metrics["macro_f1"], -val_loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.head.state_dict().items()}
        if epoch - best_epoch >= config["patience"]:
            break
    model.head.load_state_dict(best_state, strict=True)
    return history, best_epoch


def toggle_question_marks(text: str) -> str:
    if any(mark in text for mark in QUESTION_MARKS):
        return text.translate(str.maketrans(QUESTION_MARKS, " " * len(QUESTION_MARKS)))
    return text.rstrip() + "?"


def shortcut_report(data: dict[str, Partition]) -> dict:
    report = {}
    for split, part in data.items():
        punctuation = [any(mark in text for mark in QUESTION_MARKS) for text in part.texts]
        lengths = {}
        for label in LABEL_ORDER:
            words = [len(text.split()) for text, y in zip(part.texts, part.labels) if y == label]
            marks = sum(mark for mark, y in zip(punctuation, part.labels) if y == label)
            lengths[label] = {"rows": len(words), "with_question_mark": marks, "question_mark_rate": marks / len(words),
                              "mean_words": float(np.mean(words)), "median_words": float(np.median(words)),
                              "min_words": min(words), "max_words": max(words)}
        report[split] = {
            "by_label": lengths, "majority_predict_0": metrics(part.labels, [0] * len(part.labels)),
            "punctuation_predict_0_if_mark": metrics(part.labels, [int(not mark) for mark in punctuation]),
            "punctuation_correct": sum(int(not mark) == y for mark, y in zip(punctuation, part.labels)),
        }
    return report


def perturbation_report(original, perturbed, cutoff: float) -> dict:
    delta = np.abs(original - perturbed)
    return {"pairs": len(delta), "threshold": cutoff, "exact_score_changes": int(np.count_nonzero(delta)),
            "max_absolute_score_change": float(delta.max()),
            "decision_flips": int(np.sum(threshold_labels(original, cutoff) != threshold_labels(perturbed, cutoff)))}


def run_training(root: Path = ROOT) -> dict:
    out = root / OUTPUT
    if out.exists():
        raise ValueError("Distress experiment directory already exists; use verify")
    start = perf_counter()
    data, record, snapshot = check_preregistration(root)
    set_cpu_seed()
    encoder, tokenizer = load_pretrained(snapshot)
    cap, lengths = length_audit(data, tokenizer)
    if (cap, lengths) != (record["max_sequence_length"], record["token_lengths_train_validation"]):
        raise ValueError("Token length audit differs from preregistration")
    config = TRAINING["distilbert"]
    model = FrozenDistressEncoder(encoder, hidden_size=config["hidden_size"], dropout=config["dropout"])
    before = encoder_digest(encoder)
    train, validation = data["train"], data["validation"]
    perturbations = tuple(toggle_question_marks(text) for text in validation.texts)

    timer = perf_counter()
    baseline = baseline_pipeline().fit(train.texts, train.labels)
    baseline_seconds = perf_counter() - timer
    baseline_result = {split: baseline_scores(baseline, part.texts) for split, part in data.items()}
    baseline_perturbed = baseline_scores(baseline, perturbations)

    timer = perf_counter()
    tensors = {
        split: TensorDataset(model.features(tokenizer, part.texts, cap, config["batch_size"]),
                             torch.tensor(part.labels, dtype=torch.long))
        for split, part in data.items()
    }
    feature_seconds = perf_counter() - timer
    timer = perf_counter()
    history, best_epoch = fit_head(model, tensors["train"], tensors["validation"])
    head_seconds = perf_counter() - timer
    transformer_result, transformer_loss = {}, {}
    for split, tensor_data in tensors.items():
        transformer_loss[split], transformer_result[split] = evaluate_head(model, *tensor_data.tensors)
    _, transformer_perturbed = evaluate_head(
        model, model.features(tokenizer, perturbations, cap, config["batch_size"]), tensors["validation"].tensors[1]
    )
    if encoder_digest(encoder) != before or any(param.requires_grad for param in encoder.parameters()):
        raise ValueError("Frozen encoder changed")

    score_sets = {"baseline": baseline_result, "distilbert": transformer_result}
    selected, grid = select_configuration(validation.labels, {name: v["validation"] for name, v in score_sets.items()})
    results = {}
    for name, scores in score_sets.items():
        own, _ = select_configuration(validation.labels, {name: scores["validation"]})
        cutoff = own["threshold"] if own["threshold"] is not None else 0.5
        perturbed = baseline_perturbed if name == "baseline" else transformer_perturbed
        results[name] = {
            "operating_point": own, "reported_threshold": cutoff,
            "metrics": {split: metrics(part.labels, threshold_labels(scores[split], cutoff))
                        for split, part in data.items()},
            "loss": ({split: float(log_loss(part.labels, scores[split], labels=LABEL_ORDER))
                      for split, part in data.items()} if name == "baseline" else transformer_loss),
            "validation_punctuation_perturbation": perturbation_report(scores["validation"], perturbed, cutoff),
        }
    report = {
        "models": results, "selected": selected, "threshold_grid": grid, "shortcut_baselines": shortcut_report(data),
        "validation_groups": 16, "training_groups": 70, "token_lengths": lengths,
        "distilbert": {"epochs_ran": len(history), "best_epoch": best_epoch, "history": history,
                       "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
                       "trainable_head_parameters": sum(p.numel() for p in model.head.parameters()),
                       "encoder_sha256_before_and_after": before, "encoder_unchanged": True},
        "seconds": {"baseline_fit": baseline_seconds, "frozen_features": feature_seconds,
                    "head_fit": head_seconds, "through_validation": perf_counter() - start},
        "scored_partitions": ["train", "validation"],
    }
    out.mkdir(exist_ok=False, parents=True)
    torch_head = {name: tensor.detach().contiguous() for name, tensor in model.head.state_dict().items()}
    joblib.dump(baseline, out / ARTIFACTS[0], compress=3)
    save_file(torch_head, out / ARTIFACTS[1])
    write_once(out / "validation.json", json_bytes(report))
    write_once(out / "preregistration.json", (root / REGISTRATION).read_bytes())
    seal = {
        "files": {name: file_sha256(out / name) for name in ARTIFACTS}, "hashes": record["hashes"],
        "selected": selected, "label_order": record["label_order"], "environment": record["environment"],
        "preprocessing": record["preprocessing"], "encoder_snapshot": record["encoder_snapshot"],
        "max_sequence_length": cap, "architecture": record["architectures"],
    }
    write_once(out / MODEL_FREEZE, json_bytes(seal))
    return report


def check_artifacts(out: Path, record: dict) -> dict:
    seal = json.loads((out / MODEL_FREEZE).read_bytes())
    if set(seal["files"]) != set(ARTIFACTS):
        raise ValueError("Unexpected experiment artifact list")
    for name, checksum in seal["files"].items():
        if file_sha256(out / name) != checksum:
            raise ValueError(f"Experiment artifact SHA-256 mismatch: {name}")
    if (out / "preregistration.json").read_bytes() != json_bytes(record):
        raise ValueError("Experiment preregistration mismatch")
    for freeze_key, registration_key in {
        "hashes": "hashes", "environment": "environment", "label_order": "label_order",
        "preprocessing": "preprocessing", "encoder_snapshot": "encoder_snapshot",
        "max_sequence_length": "max_sequence_length", "architecture": "architectures",
    }.items():
        if seal[freeze_key] != record[registration_key]:
            raise ValueError(f"Incompatible experiment metadata: {freeze_key}")
    report = json.loads((out / "validation.json").read_bytes())
    if seal["selected"] != report["selected"] or report["scored_partitions"] != ["train", "validation"]:
        raise ValueError("Experiment selection or split scope mismatch")
    head = load_file(out / ARTIFACTS[1], device="cpu")
    shapes = {"1.weight": (2, TRAINING["distilbert"]["hidden_size"]), "1.bias": (2,)}
    if {name: tuple(tensor.shape) for name, tensor in head.items()} != shapes or not all(
        tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item() for tensor in head.values()
    ):
        raise ValueError("Incompatible DistilBERT head")
    return seal


def verify_experiment(root: Path = ROOT) -> dict:
    _, record, _ = check_preregistration(root)
    return check_artifacts(root / OUTPUT, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preregister", "train", "verify"))
    command = parser.parse_args().command
    if command == "preregister":
        record = preregister()
        print("Preregistered before training. Token cap:", record["max_sequence_length"])
    elif command == "train":
        result = run_training()
        selected = result["selected"]
        print(f"Validation selection: {selected['model']} at {selected['threshold']}. Gate: {selected['passes_gate']}")
    else:
        verify_experiment()
        print("Phase 2 artifact integrity passed without deserializing the logistic regression pickle.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Phase 2 blocked: {exc}") from exc
