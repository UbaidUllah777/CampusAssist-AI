"""Small fictional fixtures for Phase 2 scoring, selection and integrity."""
import json

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
from torch.utils.data import TensorDataset
from transformers import DistilBertConfig, DistilBertModel

from src import distress_classifier as classifier
from src import train_distress as training
from src.distress_challenge import write_once
from src.distress_data_preparation import json_bytes


def test_tfidf_fits_training_vocabulary_only():
    texts = ("I don't need a room", "I feel scared", "where is the room", "I can't manage today")
    model = classifier.baseline_pipeline().fit(texts, [0, 1, 0, 1])
    vectorizer = model.named_steps["tfidf"]
    before = vectorizer.idf_.copy()
    scores = classifier.baseline_scores(model, ["Mysteryvalidationword, can you help?"])
    assert "mysteryvalidationword" not in vectorizer.vocabulary_
    assert "don't" in vectorizer.vocabulary_ and "can't manage" in vectorizer.vocabulary_
    assert np.array_equal(vectorizer.idf_, before)
    assert scores.shape == (1,) and 0 <= scores[0] <= 1
    assert list(model.classes_) == [0, 1]


@pytest.mark.parametrize("mark", ["?", "？", "﹖", "؟"])
def test_question_mark_transform_preserves_meaningful_words(mark):
    text = "  I don’t feel safe" + mark + "  I can't settle. "
    assert classifier.clean_text(text) == "I don’t feel safe I can't settle."
    assert classifier.clean_text(text) == classifier.clean_text(training.toggle_question_marks(text))


def test_added_question_mark_is_invariant_in_baseline():
    model = classifier.baseline_pipeline().fit(["a room change", "I need personal support"], [0, 1])
    original = ("A room change, please. ", "I need personal support?")
    changed = tuple(training.toggle_question_marks(t) for t in original)
    a, b = (classifier.baseline_scores(model, texts) for texts in (original, changed))
    assert np.array_equal(a, b)
    assert training.perturbation_report(a, b, 0.5)["decision_flips"] == 0


def tiny_model():
    config = DistilBertConfig(vocab_size=24, dim=8, hidden_dim=12, n_layers=1, n_heads=2)
    return classifier.FrozenDistressEncoder(DistilBertModel(config), hidden_size=8)


def test_encoder_stays_frozen_and_eval_during_head_fit(monkeypatch):
    training.set_cpu_seed()
    model = tiny_model()
    before = training.encoder_digest(model.encoder)
    model.train()
    assert model.head.training and not model.encoder.training
    assert all(not p.requires_grad for p in model.encoder.parameters())
    features = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 32
    data = TensorDataset(features, torch.tensor([0, 1, 0, 1]))
    small = {**classifier.TRAINING["distilbert"], "max_epochs": 3, "patience": 2}
    monkeypatch.setitem(classifier.TRAINING, "distilbert", small)
    history, best = training.fit_head(model, data, data)
    assert 1 <= best <= len(history) <= 3
    assert all(p.grad is None for p in model.encoder.parameters())
    assert training.encoder_digest(model.encoder) == before
    loss, scores = training.evaluate_head(model, *data.tensors)
    assert loss == pytest.approx(history[best - 1]["validation_loss"])
    assert np.isfinite(scores).all()


def test_cpu_seed_reproduces_head_initialization():
    training.set_cpu_seed()
    first = tiny_model().head.state_dict()
    training.set_cpu_seed()
    second = tiny_model().head.state_dict()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert torch.are_deterministic_algorithms_enabled()


def test_binary_positive_class_is_second_logit():
    logits = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [0.0, 0.0]])
    scores = classifier.positive_scores(logits)
    assert scores[0] < 0.01 and scores[1] > 0.99 and scores[2] == 0.5
    assert classifier.threshold_labels(scores, 0.5).tolist() == [0, 1, 1]


@pytest.mark.parametrize("scores", [[float("nan")], [float("inf")], [-0.1], [1.1], [[0.5]]])
def test_invalid_probability_outputs_raise(scores):
    with pytest.raises(ValueError, match="Invalid positive-class"):
        classifier.threshold_labels(scores, 0.5)


def test_cutoff_includes_equality():
    cutoff = 0.3
    assert classifier.threshold_labels([np.nextafter(cutoff, 0), cutoff, 1], cutoff).tolist() == [0, 1, 1]


def test_selection_prefers_pass_then_documented_final_ties():
    expected = [0, 0, 1, 1]
    good = np.array([0.25, 0.30, 0.70, 0.75])
    wrong = np.array([0.75, 0.70, 0.30, 0.25])
    choice, grid = classifier.select_configuration(expected, {"baseline": good, "distilbert": wrong})
    assert choice["model"] == "baseline" and choice["passes_gate"]
    assert choice["threshold"] == 0.5 and len(grid) == 38
    tied, _ = classifier.select_configuration(expected, {"baseline": good, "distilbert": good})
    assert (tied["model"], tied["threshold"]) == ("distilbert", 0.5)


def test_failed_gate_retains_only_nondegenerate_experiment():
    choice, _ = classifier.select_configuration([0, 0, 1, 1], {"baseline": np.array([.85, .75, .2, .1])})
    assert choice["model"] == "baseline" and choice["nondegenerate"] and not choice["passes_gate"]
    absent, grid = classifier.select_configuration([0, 1], {"baseline": np.array([.5, .5])})
    assert absent == {"model": None, "threshold": None, "passes_gate": False}
    assert all(not row["passes_gate"] for row in grid)


def test_metrics_denominators_and_undefined_precision():
    m = classifier.metrics([0, 0, 1, 1], [0, 0, 0, 0])
    assert m["support"] == [2, 2] and m["confusion_matrix"] == [[2, 0], [2, 0]]
    assert m["precision"] is None and m["false_negative_rate"] == 1 and m["f2"] == 0


def test_held_out_and_challenge_texts_cannot_enter_development_partitions():
    class Reserved(dict):
        def __getitem__(self, key):
            assert key == "split", "Reserved text or labels were accessed"
            return super().__getitem__(key)
    dev = [{"split": split, "text": "fixture", "distress_label": label}
           for split in ("train", "validation") for label in (0, 1)]
    data = training.development_partitions(dev + [Reserved(split="test"), Reserved(split="challenge")])
    assert set(data) == {"train", "validation"}
    assert all(part.labels == (0, 1) for part in data.values())


@pytest.fixture
def local_artifacts(tmp_path):
    record = {
        "hashes": {}, "environment": {}, "label_order": [0, 1],
        "preprocessing": classifier.PREPROCESSING, "encoder_snapshot": {},
        "max_sequence_length": 40, "architectures": classifier.TRAINING,
    }
    selected = {"model": "distilbert", "threshold": 0.5, "passes_gate": True}
    baseline, head, validation, registration = training.ARTIFACTS
    (tmp_path / baseline).write_bytes(b"Not a pickle; verification must only hash it.")
    save_file({"1.weight": torch.zeros(2, 768), "1.bias": torch.zeros(2)}, tmp_path / head)
    (tmp_path / validation).write_bytes(json_bytes({"selected": selected, "scored_partitions": ["train", "validation"]}))
    (tmp_path / registration).write_bytes(json_bytes(record))
    frozen = {**record, "architecture": record["architectures"], "selected": selected,
              "files": {name: training.file_sha256(tmp_path / name) for name in training.ARTIFACTS}}
    (tmp_path / training.MODEL_FREEZE).write_bytes(json_bytes(frozen))
    return tmp_path, record


def test_verify_checksums_without_unpickling(local_artifacts):
    path, record = local_artifacts
    assert training.check_artifacts(path, record)["selected"]["model"] == "distilbert"
    (path / training.ARTIFACTS[0]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        training.check_artifacts(path, record)


def test_missing_and_incompatible_artifacts(local_artifacts):
    path, record = local_artifacts
    head = path / "distilbert_head.safetensors"
    head.unlink()
    with pytest.raises(FileNotFoundError):
        training.check_artifacts(path, record)
    save_file({"1.weight": torch.zeros(3, 768), "1.bias": torch.zeros(3)}, head)
    freeze = path / training.MODEL_FREEZE
    seal = json.loads(freeze.read_bytes())
    seal["files"][head.name] = training.file_sha256(head)
    freeze.write_bytes(json_bytes(seal))
    with pytest.raises(ValueError, match="Incompatible DistilBERT head"):
        training.check_artifacts(path, record)


def test_write_once_and_experiment_refuse_replacement(tmp_path):
    protected = tmp_path / "sealed.json"
    write_once(protected, b"original")
    write_once(protected, b"original")
    with pytest.raises(ValueError, match="Refusing to replace"):
        write_once(protected, b"replacement")
    assert protected.read_bytes() == b"original"
    (tmp_path / training.OUTPUT).mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        training.run_training(tmp_path)
