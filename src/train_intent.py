"""Train and validate intent models using the approved Phase 2 freeze."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from safetensors.torch import save_file
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from .data_preparation import (
    FALLBACK_FIELDS, FAQ_FIELDS, INTENT_FIELDS, LABELS, ROOT, json_bytes, digest, read_csv,
    validate_faqs, validate_corpus,
)
from .intent_classifier import (
    BASELINE_FILE, HEAD_FILE, LABEL_FILE, LABEL_MAPPING, MODEL_DIR, MODEL_METADATA, SNAPSHOT_FILES, THRESHOLD_FILE,
    TRAINING_CONFIG, FrozenDistilBertIntent, file_sha256, frozen_features, load_pretrained,
    make_baseline, pretrained_snapshot, token_length_summary,
)
from .intent_validation import classification_metrics, select_threshold


REPORTS = ROOT / "reports/metrics"
METRICS = REPORTS / "intent_validation.json"
HISTORY = REPORTS / "intent_training_history.json"


@dataclass(frozen=True)
class TextSplit:
    texts: list[str]
    labels: list[int]


@dataclass(frozen=True)
class TrainingData:
    train: TextSplit
    validation: TextSplit
    fallback_texts: list[str]
    fallback_cases: list[str]


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def verified_training_data(
    approved: dict, processed: Path, frozen_path: Path, audit: Path, phase2_metrics: Path,
) -> TrainingData:
    """Verify all approved bytes and assignments, then expose only permitted rows."""
    fields = {"faq_seed.csv": FAQ_FIELDS, "intent_dataset.csv": INTENT_FIELDS,
              "fallback_evaluation.csv": FALLBACK_FIELDS}
    frozen = read_json(frozen_path)
    metrics = read_json(phase2_metrics)
    actual = {name: file_sha256(processed / name) for name in fields}
    if actual != approved["datasets"] or actual != frozen["dataset_sha256"] or actual != metrics["dataset_sha256"]:
        raise ValueError("CSV checksums differ from the approved Phase 2 dataset")
    assignments = read_json(audit / "group_assignments.json")
    if digest(json_bytes(assignments)) != approved["split_sha256"] or approved["split_sha256"] != metrics["split_sha256"]:
        raise ValueError("Group assignments differ from the approved Phase 2 split")
    if metrics["label_mapping"] != LABEL_MAPPING:
        raise ValueError("Label mapping differs from the approved order")
    manifest = read_json(audit / "source_manifest.json")
    faq, intents, fallback = (read_csv(processed / name, schema) for name, schema in fields.items())
    validate_faqs(faq, {item["filename"]: item["page_count"] for item in manifest["sources"]})
    validate_corpus(intents, fallback, {row["faq_id"]: row for row in faq}, manifest["near_duplicate_reviews"])
    for name, records in (("intent", intents), ("fallback", fallback)):
        actual_groups = {row["group_id"]: row["split"] for row in records}
        if actual_groups != assignments[name] or actual_groups != frozen[f"{name}_groups"]:
            raise ValueError(f"{name} rows disagree with the frozen group assignments")

    def subset(name: str) -> TextSplit:
        selected = [row for row in intents if row["split"] == name]
        return TextSplit([row["text"] for row in selected], [LABEL_MAPPING[row["intent"]] for row in selected])

    unsupported = [row for row in fallback if row["split"] == "validation"]
    return TrainingData(subset("train"), subset("validation"), [row["text"] for row in unsupported],
                        [row["case_type"] for row in unsupported])


@torch.no_grad()
def evaluate_head(model: FrozenDistilBertIntent, features: Tensor, labels: Tensor) -> tuple[float, np.ndarray]:
    """Compute evaluation loss and probabilities from cached permitted features."""
    model.eval()
    logits = model.head(features)
    return nn.functional.cross_entropy(logits, labels).item(), logits.softmax(dim=1).cpu().numpy()


def fit_head(
    model: FrozenDistilBertIntent, train: TensorDataset, validation: TensorDataset, params: dict, seed: int,
) -> tuple[list[dict], int]:
    """Optimize only the head and restore the highest macro-F1 checkpoint."""
    batches = DataLoader(train, batch_size=params["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    history = []
    best_key = (-float("inf"), -float("inf"))
    best_state = {}
    best_epoch = 0
    for epoch in range(1, params["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for features, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.head(features), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.numel()
        train_loss, train_scores = evaluate_head(model, *train.tensors)
        val_loss, val_scores = evaluate_head(model, *validation.tensors)
        train_expected, val_expected = train.tensors[1].numpy(), validation.tensors[1].numpy()
        val_metrics = classification_metrics(val_expected, val_scores.argmax(axis=1))
        history.append({
            "epoch": epoch, "optimizer_mean_loss": loss_sum / len(train), "train_loss": train_loss,
            "train_accuracy": float(np.mean(train_expected == train_scores.argmax(axis=1))),
            "validation_loss": val_loss, "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
        })
        key = (val_metrics["macro_f1"], -val_loss)
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.head.state_dict().items()}
        if epoch - best_epoch >= params["patience"]:
            break
    model.head.load_state_dict(best_state, strict=True)
    model.eval()
    return history, best_epoch


def save_artifacts(baseline, model: FrozenDistilBertIntent, config: dict, metadata: dict,
                   selected: dict, output: Path) -> None:
    """Write trusted local artifacts and publish the integrity manifest last."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".run-", dir=output) as tmp:
        root = Path(tmp)
        joblib.dump(baseline, root / BASELINE_FILE, compress=3)
        save_file(model.head.state_dict(), root / HEAD_FILE)
        (root / TRAINING_CONFIG).write_bytes(json_bytes(config))
        (root / LABEL_FILE).write_bytes(json_bytes(LABEL_MAPPING))
        (root / THRESHOLD_FILE).write_bytes(json_bytes(selected))
        names = (BASELINE_FILE, HEAD_FILE, TRAINING_CONFIG, LABEL_FILE, THRESHOLD_FILE)
        metadata["artifact_sha256"] = {name: file_sha256(root / name) for name in names}
        (root / MODEL_METADATA).write_bytes(json_bytes(metadata))
        for name in (*names, MODEL_METADATA):
            (root / name).replace(output / name)


def run_training(config: dict) -> dict:
    """Fit both models and publish aggregate metrics using validation only."""
    data = verified_training_data(config["phase2"], ROOT / "data/processed",
                                  ROOT / "data/raw/local/phase2/frozen_splits.json",
                                  ROOT / "data/private/phase2", REPORTS / "data_preparation.json")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)

    start = perf_counter()
    baseline = make_baseline(seed, **config["baseline"]).fit(data.train.texts, data.train.labels)
    baseline_fit_seconds = perf_counter() - start
    train_baseline = baseline.predict_proba(data.train.texts)
    val_baseline = baseline.predict_proba(data.validation.texts)
    out_baseline = baseline.predict_proba(data.fallback_texts)
    class_order = list(range(len(LABELS)))
    if baseline.classes_.tolist() != class_order:
        raise ValueError("Baseline class order is inconsistent")

    params = config["transformer"]
    start = perf_counter()
    snapshot = pretrained_snapshot(params["model_id"], params["revision"])
    encoder, tokenizer = load_pretrained(snapshot)
    model = FrozenDistilBertIntent(encoder, params["dropout"])
    max_length, batch_size = params["max_length"], params["batch_size"]
    if not 2 <= max_length <= encoder.config.max_position_embeddings:
        raise ValueError("Configured token length exceeds the encoder limits")
    safe_splits = {"train": data.train.texts, "validation": data.validation.texts,
                   "fallback_validation": data.fallback_texts}
    token_audit = {name: token_length_summary(tokenizer, texts, max_length) for name, texts in safe_splits.items()}
    features = {name: frozen_features(model, tokenizer, texts, max_length, batch_size)
                for name, texts in safe_splits.items()}
    feature_seconds = perf_counter() - start
    train = TensorDataset(features["train"], torch.tensor(data.train.labels, dtype=torch.long))
    validation = TensorDataset(features["validation"], torch.tensor(data.validation.labels, dtype=torch.long))

    start = perf_counter()
    history, best_epoch = fit_head(model, train, validation, params, seed)
    head_fit_seconds = perf_counter() - start
    train_loss, train_transformer = evaluate_head(model, *train.tensors)
    val_loss, val_transformer = evaluate_head(model, *validation.tensors)
    with torch.inference_mode():
        out_transformer = model.head(features["fallback_validation"]).softmax(dim=1).numpy()

    frozen = sum(item.numel() for item in model.parameters() if not item.requires_grad)
    trainable = sum(item.numel() for item in model.parameters() if item.requires_grad)
    metadata = {
        "format_version": 1, "device": "cpu", "deterministic_algorithms": True,
        "encoder_model_id": params["model_id"], "encoder_revision": snapshot.name,
        "tokenizer_revision": snapshot.name, "encoder_config": read_json(snapshot / "config.json"),
        "snapshot_sha256": {name: file_sha256(snapshot / name) for name in SNAPSHOT_FILES},
        "parameter_counts": {"total": frozen + trainable, "frozen": frozen, "trainable": trainable},
        "package_versions": {name: version(name) for name in (
            "torch", "transformers", "huggingface-hub", "safetensors", "numpy", "scipy", "scikit-learn", "joblib",
        )},
    }
    reports = {}
    for name, training_scores, validation_scores, fallback_scores in (
        ("baseline", train_baseline, val_baseline, out_baseline),
        ("distilbert", train_transformer, val_transformer, out_transformer),
    ):
        threshold, sweep = select_threshold(validation_scores, data.validation.labels, fallback_scores,
                                            data.fallback_cases, config["threshold"]["step_percent"])
        reports[name] = {
            "training_accuracy": float(np.mean(np.asarray(data.train.labels) == training_scores.argmax(axis=1))),
            "validation": classification_metrics(data.validation.labels, validation_scores.argmax(axis=1)),
            "threshold_selection": threshold, "threshold_sweep": sweep,
        }
    reports["baseline"]["fit_seconds"] = round(baseline_fit_seconds, 3)
    reports["distilbert"].update(training_loss=train_loss, validation_loss=val_loss,
                                 completed_epochs=len(history), best_epoch=best_epoch,
                                 feature_setup_seconds=round(feature_seconds, 3),
                                 head_fit_seconds=round(head_fit_seconds, 3))
    selected_model = max(reports, key=lambda name: reports[name]["validation"]["macro_f1"])
    selection = {"model": selected_model, "threshold": reports[selected_model]["threshold_selection"]["threshold"]}
    metadata["selected_model"] = selected_model
    thresholds = {name: result["threshold_selection"]["threshold"] for name, result in reports.items()}
    save_artifacts(baseline, model, config, metadata, {**selection, "by_model": thresholds}, MODEL_DIR)

    summary = {
        "labels": LABEL_MAPPING, "configuration": config, "model_metadata": metadata,
        "rows_used": {"train": len(data.train.labels), "validation": len(data.validation.labels),
                      "fallback_validation": len(data.fallback_cases)},
        "tokenization_audit": token_audit, "model_selection": selection, "models": reports,
        "held_out_performance_evaluated": False,
    }
    HISTORY.write_bytes(json_bytes({"best_epoch": best_epoch, "epochs": history}))
    METRICS.write_bytes(json_bytes(summary))
    return summary


def main() -> None:
    """Fetch the pinned public model or train the local intent models."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("fetch", "train"))
    args = cli.parse_args()
    config = yaml.safe_load((ROOT / "params.yaml").read_bytes())["intent"]
    params = config["transformer"]
    if args.command == "fetch":
        snapshot = pretrained_snapshot(params["model_id"], params["revision"], download=True)
        print(f"Verified official pretrained snapshot {snapshot.name}.")
    else:
        summary = run_training(config)
        for name, report in summary["models"].items():
            print(f"{name}: validation macro F1 {report['validation']['macro_f1']:.4f}")
        print(f"Selected {summary['model_selection']['model']} for provisional inference.")


if __name__ == "__main__":
    main()
