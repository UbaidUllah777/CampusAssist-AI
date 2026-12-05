"""Phase 3 unit tests using fictional data and a tiny local transformer."""

from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
import torch
from torch.utils.data import TensorDataset
from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

from src import data_preparation as prep
from src import inference
from src.intent_classifier import (
    BASELINE_FILE, LABEL_FILE, LABEL_MAPPING, MODEL_METADATA, SNAPSHOT_FILES, FrozenDistilBertIntent,
    make_baseline, token_length_summary, tokenize,
)
from src.intent_validation import classification_metrics, fallback_metrics, select_threshold
from src.train_intent import fit_head, save_artifacts, verified_training_data


@pytest.fixture
def tiny_model(tmp_path: Path):
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "fee", "schedule", "class", "bursary", "?"]
    file = tmp_path / "vocab.txt"
    file.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = DistilBertTokenizerFast(vocab_file=str(file))
    torch.manual_seed(42)
    encoder = DistilBertModel(DistilBertConfig(vocab_size=len(tokenizer), dim=16, hidden_dim=32,
                                               n_layers=1, n_heads=2, max_position_embeddings=24))
    return FrozenDistilBertIntent(encoder, dropout=0.2), tokenizer


@pytest.fixture
def fictional_freeze(tmp_path: Path):
    phrases = [
        ("Check bursary award", "Grant application details", "Scholarship renewal help"),
        ("View unpaid fee invoice", "Tuition deposit deadline", "Bank receipt question"),
        ("How to request reimbursement", "Withdraw from program", "Refund deadline information"),
        ("Where to add electives", "Lab registration question", "Drop economics class"),
        ("Calendar shows wrong session", "Find timetable room", "Print schedule offline"),
        ("Reset portal password", "Missing login code", "Recover locked account"),
    ]
    rows = []
    for label, texts in zip(prep.LABELS, phrases, strict=True):
        for split, text in zip(("train", "validation", "test"), texts, strict=True):
            index = len(rows) + 1
            rows.append({"query_id": f"intent-{index:03}", "text": text, "intent": label,
                         "source_faq_id": "", "group_id": f"scenario-{index:03}", "example_origin": "synthetic",
                         "split": split})
    fallback_rows = [
        {"query_id": f"fallback-{index:03}", "text": text, "case_type": case,
         "group_id": f"fallback-{index:03}", "example_origin": "synthetic", "split": split}
        for index, (text, case, split) in enumerate([
            ("Unclear website service trouble", "ambiguous", "validation"),
            ("Query mixes separate requests", "ambiguous", "test"),
            ("Join chess club", "out_of_scope", "validation"),
            ("Buy gym equipment", "out_of_scope", "test"),
        ], 1)
    ]
    faq = {"faq_id": "faq-001", "question": "What is the fictional invoice process?", "answer": "Fictional.",
           "intent": "tuition_payments", "source_document": "fixture.pdf", "source_page": "1",
           "source_url": "", "verification_status": "historical_unverified", "verified_on": ""}
    csvs = {
        "faq_seed.csv": prep.csv_bytes([faq], prep.FAQ_FIELDS),
        "intent_dataset.csv": prep.csv_bytes(rows, prep.INTENT_FIELDS),
        "fallback_evaluation.csv": prep.csv_bytes(fallback_rows, prep.FALLBACK_FIELDS),
    }
    processed, audit = tmp_path / "processed", tmp_path / "audit"
    processed.mkdir()
    audit.mkdir()
    for name, body in csvs.items():
        (processed / name).write_bytes(body)
    groups = {name: {row["group_id"]: row["split"] for row in examples}
              for name, examples in (("intent", rows), ("fallback", fallback_rows))}
    checksums = {name: prep.digest(body) for name, body in csvs.items()}
    split_sha = prep.digest(prep.json_bytes(groups))
    recipe, metrics = tmp_path / "frozen.json", tmp_path / "metrics.json"
    recipe.write_bytes(prep.json_bytes({"dataset_sha256": checksums, "intent_groups": groups["intent"],
                                       "fallback_groups": groups["fallback"]}))
    metrics.write_bytes(prep.json_bytes({"dataset_sha256": checksums, "split_sha256": split_sha,
                                        "label_mapping": LABEL_MAPPING}))
    (audit / "group_assignments.json").write_bytes(prep.json_bytes(groups))
    (audit / "source_manifest.json").write_bytes(prep.json_bytes({
        "sources": [{"filename": "fixture.pdf", "page_count": 1}], "near_duplicate_reviews": [],
    }))
    return {"datasets": checksums, "split_sha256": split_sha}, processed, recipe, audit, metrics


def test_approved_order_and_training_only_tfidf(fictional_freeze):
    assert LABEL_MAPPING == {
        "financial_aid_awards": 0, "tuition_payments": 1, "refunds_withdrawals": 2,
        "course_registration": 3, "timetable_access": 4, "student_portal_access": 5,
    }
    data = verified_training_data(*fictional_freeze)
    baseline = make_baseline(42, (1, 2), 1.0, 1000).fit(data.train.texts, data.train.labels)
    vocabulary = baseline.named_steps["tfidf"].vocabulary_
    assert "bursary award" in vocabulary and "grant" not in vocabulary and "scholarship" not in vocabulary
    assert baseline.predict_proba(data.validation.texts).shape == (6, 6)
    assert data.fallback_texts == ["Unclear website service trouble", "Join chess club"]


@pytest.mark.parametrize(("path_index", "filename", "message"), [
    (1, "intent_dataset.csv", "CSV checksums"),
    (3, "group_assignments.json", "Group assignments"),
])
def test_reject_changed_frozen_inputs(fictional_freeze, path_index, filename, message):
    path = fictional_freeze[path_index] / filename
    if filename.endswith(".json"):
        groups = json.loads(path.read_bytes())
        groups["intent"]["scenario-001"] = "test"
        path.write_bytes(prep.json_bytes(groups))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        verified_training_data(*fictional_freeze)


def test_tokenization_masks_truncation_and_encoder_shapes(tiny_model):
    model, tokenizer = tiny_model
    texts = ["fee fee fee fee fee fee fee fee", "class?"]
    batch = tokenize(tokenizer, texts, max_length=6)
    assert batch["input_ids"].shape == (2, 6) and batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].sum(dim=1).tolist() == [6, 4]
    assert model.encode(**batch).shape == (2, 16)
    assert model(**batch).shape == (2, 6)
    assert token_length_summary(tokenizer, texts, 6)["would_truncate"] == 1


def test_training_freezes_encoder_and_restores_best_head(tiny_model):
    model, tokenizer = tiny_model
    model.train()
    assert not model.encoder.training and model.head.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert sum(parameter.numel() for parameter in model.head.parameters() if parameter.requires_grad) == 102
    original = {name: weights.clone() for name, weights in model.state_dict().items()}
    features = model.encode(**tokenize(tokenizer, ["fee", "class", "schedule", "bursary"], 12))
    samples = TensorDataset(features, torch.tensor([1, 3, 4, 0]))
    settings = {"batch_size": 2, "learning_rate": 0.01, "weight_decay": 0.01, "max_epochs": 4, "patience": 2}
    history, best_epoch = fit_head(model, samples, samples, settings, 42)
    best = max(history, key=lambda row: (row["validation_macro_f1"], -row["validation_loss"]))
    assert best_epoch == best["epoch"]
    actual_loss = torch.nn.functional.cross_entropy(model.head(features), samples.tensors[1]).item()
    assert actual_loss == pytest.approx(best["validation_loss"])
    assert all(torch.equal(weights, original[name]) for name, weights in model.state_dict().items()
               if name.startswith("encoder."))
    assert not torch.equal(model.state_dict()["head.1.weight"], original["head.1.weight"])
    assert not model.training and not model.encoder.training


def test_metrics_count_missing_predictions_and_zero_accepted():
    report = classification_metrics([0, 1, 1], [0, 0, 0])
    assert report["accuracy"] == pytest.approx(1 / 3)
    assert report["per_class"]["tuition_payments"] == {"precision": 0, "recall": 0, "f1": 0, "support": 2}
    assert np.asarray(report["confusion_matrix"]).shape == (6, 6)
    inside = np.array([[0.7, 0.3], [0.2, 0.8]])
    outside = np.array([[0.6, 0.4], [0.51, 0.49]])
    cases = ["ambiguous", "out_of_scope"]
    none = fallback_metrics(inside, [0, 1], outside, cases, 1.0)
    assert none["in_scope"]["accuracy_among_accepted"] is None and none["in_scope"]["coverage"] == 0
    chosen, sweep = select_threshold(inside, [0, 1], outside, cases, 5)
    assert chosen["threshold"] == 0.7 and len(sweep) == 21
    assert chosen["unsupported"]["rejected"] == 2
    assert chosen["by_case_type"]["ambiguous"]["total"] == 1


@pytest.mark.parametrize("text", [None, 123, "", " \t \n", []])
def test_inference_skips_invalid_text(text):
    predictor = inference.IntentPredictor(lambda _: pytest.fail("Model was called"), threshold=0.5)
    assert predictor.predict_intent(text) == inference.fallback()


def test_prediction_threshold_score_and_invalid_scores():
    scores = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    hit = inference.IntentPredictor(lambda _: scores, 0.5).predict_intent("fictional question")
    assert hit == {"intent": "financial_aid_awards", "score": 0.5, "recommend_fallback": False}
    assert inference.IntentPredictor(lambda _: scores, 0.6).predict_intent("fictional")["recommend_fallback"]
    assert inference.IntentPredictor(lambda _: np.full(6, np.nan), 0.5).predict_intent("fictional") == inference.fallback()


def test_cutoff_matches_inference_at_float32_rounding_boundary():
    scores = np.array([0.35, 0.14, 0.14, 0.13, 0.12, 0.12], dtype=np.float32)
    cutoff = 0.35
    prediction = inference.IntentPredictor(lambda _: scores, cutoff).predict_intent("fictional")
    metrics = fallback_metrics(scores[None], [0], scores[None], ["ambiguous"], cutoff)
    assert prediction["score"] < cutoff and prediction["recommend_fallback"]
    assert metrics["in_scope"]["accepted"] == 0 and metrics["unsupported"]["rejected"] == 1


def test_local_reload_both_models_without_fitting(tmp_path, tiny_model, fictional_freeze, monkeypatch):
    model, tokenizer = tiny_model
    data = verified_training_data(*fictional_freeze)
    baseline = make_baseline(42, (1, 2), 1.0, 100).fit(data.train.texts, data.train.labels)
    snapshot = tmp_path / "rev"
    snapshot.mkdir()
    for name in SNAPSHOT_FILES:
        (snapshot / name).write_text("{}", encoding="utf-8")
    config = {"transformer": {"model_id": "fixture", "revision": "rev", "dropout": 0.2, "max_length": 12}}
    metadata = {
        "format_version": 1, "selected_model": "distilbert", "device": "cpu",
        "encoder_model_id": "fixture", "encoder_revision": "rev", "tokenizer_revision": "rev", "encoder_config": {},
        "snapshot_sha256": {name: prep.digest((snapshot / name).read_bytes()) for name in SNAPSHOT_FILES},
        "package_versions": {name: version(name) for name in
                             ("numpy", "scipy", "scikit-learn", "joblib", "torch", "transformers", "safetensors")},
    }
    output = tmp_path / "artifacts"
    selection = {"model": "distilbert", "threshold": 0.4, "by_model": {"baseline": 0.3, "distilbert": 0.4}}
    save_artifacts(baseline, model, config, metadata, selection, output)
    model.eval()
    text = "fee"
    with torch.no_grad():
        expected = model(**tokenize(tokenizer, [text], 12)).softmax(dim=1)[0].max().item()
    baseline_expected = float(baseline.predict_proba([text])[0].max())
    monkeypatch.setattr(inference, "pretrained_snapshot", lambda *args: snapshot)
    monkeypatch.setattr(inference, "load_pretrained", lambda _: (deepcopy(model.encoder), tokenizer))
    monkeypatch.setattr(Pipeline, "fit", lambda *_: pytest.fail("Inference retrained the baseline"))
    callback = inference.IntentPredictor.load(output)
    assert callback.predict_intent(text)["score"] == pytest.approx(expected)
    assert inference.IntentPredictor.load(output, model_kind="baseline").predict_intent(text)["score"] == pytest.approx(baseline_expected)
    local_labels = output / LABEL_FILE
    local_labels.write_bytes(b"{}")
    meta_file = output / MODEL_METADATA
    bad_meta = json.loads(meta_file.read_bytes())
    bad_meta["artifact_sha256"][LABEL_FILE] = prep.digest(local_labels.read_bytes())
    meta_file.write_bytes(prep.json_bytes(bad_meta))
    with pytest.raises(ValueError, match="label mapping"):
        inference.IntentPredictor.load(output)
    (output / BASELINE_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        inference.IntentPredictor.load(output)


def test_application_wrapper_caches_load_and_handles_unavailability(monkeypatch, tmp_path):
    loaded = []
    inference._predictor.cache_clear()
    monkeypatch.setattr(inference.IntentPredictor, "load",
                        lambda **options: loaded.append(options) or inference.IntentPredictor(
                            lambda _: np.array([1.0, 0, 0, 0, 0, 0]), 0.5))
    try:
        assert inference.predict_intent("fictional question")["score"] == 1.0
        assert inference.predict_intent("another question")["score"] == 1.0
        assert len(loaded) == 1
    finally:
        inference._predictor.cache_clear()
    monkeypatch.setattr(inference.IntentPredictor, "load",
                        lambda **options: (tmp_path / "missing").read_bytes())
    assert inference.predict_intent("fictional question") == inference.fallback()
