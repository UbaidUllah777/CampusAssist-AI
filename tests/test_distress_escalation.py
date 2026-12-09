"""Fictional tests for independent phrases, conservative fallback and CPU loading."""
import json
import subprocess
import sys
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest
from safetensors.torch import save
import torch
from torch import nn

from src import distress_inference as inference, distress_support, escalation
from src.distress_classifier import LABEL_ORDER, PREPROCESSING, TRAINING
from src.intent_classifier import MODEL_ID, MODEL_REVISION, SNAPSHOT_FILES


@pytest.mark.parametrize(("score", "keyword", "label", "recommend"), [
    (.50, True, 1, True), (.50, False, 1, True),
    (.499, True, 0, True), (.499, False, 0, False),
    (None, True, None, True), (None, False, None, True),
])
def test_exact_result_schema_and_decision_table(monkeypatch, score, keyword, label, recommend):
    monkeypatch.setattr(escalation, "_predict_score", lambda text: score)
    text = "I cannot keep myself safe." if keyword else "Where is the lab notice?"
    result = escalation.detect_distress(text)
    assert result == {"label": label, "score": score, "keyword_match": keyword, "recommend_escalation": recommend}
    assert label is None or type(result["label"]) is int
    assert score is None or type(result["score"]) is float


@pytest.mark.parametrize("value", [None, 20, [], "", " \t\r\n", "？…!!!", "🌀"])
def test_invalid_input_skips_runtime(monkeypatch, value):
    def unexpected(text):
        pytest.fail("Model was called")
    monkeypatch.setattr(escalation, "_predict_score", unexpected)
    assert escalation.detect_distress(value) == {
        "label": None, "score": None, "keyword_match": False, "recommend_escalation": False
    }


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.01, 1.01, "0.50", True, [0.5]])
def test_invalid_scores_are_unavailable(monkeypatch, score):
    monkeypatch.setattr(escalation, "_predict_score", lambda text: score)
    result = escalation.detect_distress("Could I check the lab timetable?")
    assert result == {"label": None, "score": None, "keyword_match": False, "recommend_escalation": True}


@pytest.mark.parametrize("failure", [ImportError, FileNotFoundError, ValueError, RuntimeError])
def test_private_runtime_failures_preserve_keyword_override(monkeypatch, capsys, caplog, failure):
    def unavailable(text):
        raise failure("internal file path and confidential message")
    monkeypatch.setattr(escalation, "_predict_score", unavailable)
    result = escalation.detect_distress("I need urgent emotional support before I go to lab.")
    assert result == {"label": None, "score": None, "keyword_match": True, "recommend_escalation": True}
    assert capsys.readouterr() == ("", "") and not caplog.records


def test_model_free_import_and_fallback_in_a_fresh_process():
    script = """
import builtins
import sys
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'safetensors', 'transformers', 'sklearn', 'numpy'}:
        raise ModuleNotFoundError(name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
from src.escalation import detect_distress, get_urgent_support
assert 'src.distress_inference' not in sys.modules
assert get_urgent_support("I might hurt myself.").resources == ("emergency", "crisis")
assert 'src.distress_inference' not in sys.modules
assert detect_distress("I can't keep myself safe.") == {
    "label": None, "score": None, "keyword_match": True, "recommend_escalation": True,
}
assert detect_distress("Where is the form?") == {
    "label": None, "score": None, "keyword_match": False, "recommend_escalation": True,
}
"""
    subprocess.run([sys.executable, "-c", script], cwd=inference.ROOT, check=True)


@pytest.mark.parametrize(("text", "expected"), [
    ("Ｉ   ＣＡＮ’Ｔ   ＣＯＰＥ.", True),
    ("I canʼt cope today.", True),
    ("Mini can't copefully is an invented phrase.", False),
    ("I can't copeology is printed on a sticker.", False),
    ("I don't think I want to die.", False),
    ("I don't think I want to die, but I cannot cope.", True),
    ("In a hypothetical scenario someone might say I want to die.", False),
    ("Hypothetically, suppose I want to die. That's the prompt.", False),
    ("In a script the actor says 'I don't want to be alive'.", False),
    ("'I can't cope' is the example title.", False),
    ("I keep thinking “I can't cope”.", True),
    ("Someone online said “I want to die” in a book discussion.", False),
    ("My roommate just texted “I might hurt myself”.", True),
    ("My friend might hurt themselves tonight.", True),
    ("In the lecture the instructor reads “I can't cope”. Personally, I feel hopeless.", True),
    ("This printer is killing me. Where's the spare one?", False),
    ("I can't go on to the next screen. It is frozen.", False),
    ("I cannot go on to the next slide, but I feel hopeless today.", True),
    ("How do I book counselling for a future appointment?", False),
    ("I need a decision on my practicum appeal and a staff member to check it.", False),
    ("I don't need personal help. I need someone to stay with me right now.", True),
])
def test_phrase_boundaries_and_scoped_context(text, expected):
    assert escalation.matches_support_phrase(text) is expected


@pytest.mark.parametrize(("text", "keyword", "urgent"), [
    ("In class I feel hopeless and need support.", True, False),
    ("In my class I might hurt myself.", True, True),
    ("For my assignment I feel hopeless.", True, False),
    ("My instructor says the grade stands, I might hurt myself.", True, True),
    ('I told my advisor "I might hurt myself".', True, True),
    ("I just told my counsellor 'I might hurt myself'.", True, True),
    ('"I might hurt myself".', True, True),
    ('"I might hurt myself" is a line in the play.', False, False),
    ("In class the actor reads 'I might hurt myself' in a script.", False, False),
    ("Suppose I might hurt myself. That's the example.", False, False),
    ("I don't think I might hurt myself.", False, False),
    ('I told my advisor "I don’t think I might hurt myself".', False, False),
    ("I don't think I feel hopeless, but I might hurt myself.", True, True),
    ("I need someone to talk to right now.", True, False),
    ("I need an advisor to review my timetable appeal.", False, False),
    (None, False, False),
])
def test_review_context_and_urgent_selection_with_negative_model(monkeypatch, text, keyword, urgent):
    monkeypatch.setattr(escalation, "_predict_score", lambda message: .20)
    result = escalation.detect_distress(text)
    assert result["label"] == (None if text is None else 0)
    assert result["keyword_match"] is result["recommend_escalation"] is keyword
    support = escalation.get_urgent_support(text)
    assert (support is not None) is urgent
    if urgent:
        assert support.resources == ("emergency", "crisis")
        assert support is distress_support.TEMPLATES["emergency_information"]


def test_urgent_resources_remain_available_when_inference_fails(monkeypatch):
    def unavailable(message):
        raise RuntimeError("tokenizer failure")
    monkeypatch.setattr(escalation, "_predict_score", unavailable)
    text = 'I told my counsellor "I might hurt myself".'
    assert escalation.detect_distress(text) == {
        "label": None, "score": None, "keyword_match": True, "recommend_escalation": True,
    }
    assert escalation.get_urgent_support(text).resources == ("emergency", "crisis")
    assert escalation.get_urgent_support("I need help coping.") is None


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(dim=768)
        self.register_buffer("marker", torch.zeros(1))
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        assert not self.training and torch.is_inference_mode_enabled()
        assert input_ids.device.type == "cpu" and attention_mask.device.type == "cpu"
        self.calls += 1
        return SimpleNamespace(last_hidden_state=torch.zeros(1, input_ids.shape[1], 768))


@pytest.fixture
def local_runtime(monkeypatch, tmp_path):
    artifact = tmp_path / "runtime"
    snapshot = tmp_path / "snapshot"
    artifact.mkdir()
    snapshot.mkdir()
    head = save({"1.weight": torch.zeros(2, 768), "1.bias": torch.zeros(2)})
    (artifact / inference.HEAD_NAME).write_bytes(head)
    monkeypatch.setattr(inference, "HEAD_SHA256", inference.file_sha256(artifact / inference.HEAD_NAME))
    for name in SNAPSHOT_FILES:
        (snapshot / name).write_text(name, encoding="utf-8")
    metadata = {
        "selected": {"model": "distilbert", "threshold": .5, "passes_gate": True},
        "label_order": list(LABEL_ORDER), "preprocessing": PREPROCESSING, "max_sequence_length": 40,
        "architecture": {"distilbert": TRAINING["distilbert"]},
        "files": {inference.HEAD_NAME: inference.HEAD_SHA256},
        "environment": {"python": inference.platform.python_version(),
                        "packages": {name: inference.version(name) for name in inference.RUNTIME_PACKAGES}},
        "encoder_snapshot": {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                             "file_sha256": {name: inference.file_sha256(snapshot / name) for name in SNAPSHOT_FILES}},
    }
    def seal():
        (artifact / inference.FREEZE_NAME).write_text(json.dumps(metadata), encoding="utf-8")
        monkeypatch.setattr(inference, "FREEZE_SHA256", inference.file_sha256(artifact / inference.FREEZE_NAME))
    seal()
    model = TinyEncoder()
    class Tokenizer:
        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is False
            assert not any(mark in text for mark in PREPROCESSING["replace_with_space"])
            size = len(text.split()) + 2
            return {"input_ids": torch.zeros((1, size), dtype=torch.long),
                    "attention_mask": torch.ones((1, size), dtype=torch.long)}
    monkeypatch.setattr(inference, "load_pretrained", lambda directory: (model, Tokenizer()))
    return SimpleNamespace(artifact=artifact, snapshot=snapshot, model=model, metadata=metadata, seal=seal)


def test_runtime_bundled_files_only_and_frozen_cpu_eval(local_runtime):
    f = local_runtime
    assert {p.name for p in f.artifact.iterdir()} == {inference.HEAD_NAME, inference.FREEZE_NAME}
    runtime = inference.load_runtime(f.artifact, f.snapshot)
    assert not runtime.model.training and not runtime.model.encoder.training
    assert all(not param.requires_grad and param.device.type == "cpu" for param in runtime.model.parameters())
    assert runtime.score("Can I ask where the class is？") == .5
    assert f.model.calls == 1


def test_token_overflow_declines_scoring_and_scans_tail(monkeypatch, local_runtime):
    f = local_runtime
    runtime = inference.load_runtime(f.artifact, f.snapshot)
    monkeypatch.setattr(escalation, "_predict_score", runtime.score)
    body = "The library has a temporary entrance today. " * 10
    neutral = escalation.detect_distress(body)
    urgent = escalation.detect_distress(body + "I don’t feel safe.")
    assert neutral == {"label": None, "score": None, "keyword_match": False, "recommend_escalation": True}
    assert urgent == {**neutral, "keyword_match": True}
    assert f.model.calls == 0


def test_token_boundary_includes_special_tokens(local_runtime):
    f = local_runtime
    runtime = inference.load_runtime(f.artifact, f.snapshot)
    assert runtime.score("note " * 38) == .5
    assert runtime.score("note " * 39) is None
    assert f.model.calls == 1


def test_character_limit_declines_before_loading_and_scans_tail(monkeypatch):
    def unexpected():
        pytest.fail("A long input should not initialize a model")
    monkeypatch.setattr(inference, "load_runtime", unexpected)
    result = escalation.detect_distress("Reading schedule. " * 700 + "I am in immediate danger.")
    assert result == {"label": None, "score": None, "keyword_match": True, "recommend_escalation": True}


@pytest.mark.parametrize(("filename", "message"), [
    (inference.FREEZE_NAME, "Unapproved distress experiment manifest"),
    (inference.HEAD_NAME, "Distress head checksum mismatch"),
    ("tokenizer.json", "Encoder snapshot checksum mismatch"),
])
def test_modified_files_fail_before_loading(monkeypatch, local_runtime, filename, message):
    f = local_runtime
    monkeypatch.setattr(inference, "load_pretrained", lambda path: pytest.fail("Loaded modified bundle"))
    folder = f.snapshot if filename in SNAPSHOT_FILES else f.artifact
    (folder / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match=message):
        inference.load_runtime(f.artifact, f.snapshot)


@pytest.mark.parametrize("filename", [inference.FREEZE_NAME, inference.HEAD_NAME, "vocab.txt"])
def test_missing_files_decline_loading(local_runtime, filename):
    f = local_runtime
    folder = f.snapshot if filename in SNAPSHOT_FILES else f.artifact
    (folder / filename).unlink()
    with pytest.raises(FileNotFoundError):
        inference.load_runtime(f.artifact, f.snapshot)


@pytest.mark.parametrize(("key", "value"), [
    ("label_order", [1, 0]), ("max_sequence_length", 41), ("preprocessing", {}),
    ("selected", {"model": "baseline", "threshold": .5, "passes_gate": True}),
    ("selected", {"model": "distilbert", "threshold": .49, "passes_gate": True}),
    ("architecture", {"distilbert": {"hidden_size": 768}}),
])
def test_incompatible_even_with_authenticated_test_manifest(local_runtime, key, value):
    f = local_runtime
    f.metadata[key] = value
    f.seal()
    with pytest.raises(ValueError, match="Incompatible distress runtime metadata"):
        inference.load_runtime(f.artifact, f.snapshot)


def test_incompatible_package_versions(local_runtime):
    f = local_runtime
    f.metadata["environment"]["packages"]["torch"] = "0.0"
    f.seal()
    with pytest.raises(ValueError, match="Incompatible distress runtime package"):
        inference.load_runtime(f.artifact, f.snapshot)


def test_head_state_is_validated_before_strict_loading(monkeypatch, local_runtime):
    f = local_runtime
    monkeypatch.setattr(inference, "load_safetensors", lambda data: {
        "1.weight": torch.zeros(3, 768), "1.bias": torch.zeros(2)
    })
    with pytest.raises(ValueError, match="Incompatible distress head state"):
        inference.load_runtime(f.artifact, f.snapshot)


def test_successful_initialization_is_reused(monkeypatch):
    calls = []
    def load():
        calls.append(True)
        return SimpleNamespace(score=lambda text: .2)
    inference._cached_runtime.cache_clear()
    monkeypatch.setattr(inference, "load_runtime", load)
    try:
        assert inference.predict_positive_score("First fixture.") == .2
        assert inference.predict_positive_score("Second fixture.") == .2
        assert len(calls) == 1
    finally:
        inference._cached_runtime.cache_clear()


def test_resources_and_support_templates_are_static():
    resources = distress_support.RESOURCES
    assert resources["advisor"].url == "https://successportal.conestogac.on.ca/"
    assert resources["advisor"].login_required and not resources["counselling"].login_required
    assert all(urlparse(resource.url).scheme == "https" and resource.checked_on == "2026-12-09"
               for resource in resources.values())
    templates = distress_support.TEMPLATES
    assert set(templates) == {"general_distress", "complex_administration", "service_unavailable", "emergency_information"}
    assert all(set(template.resources) <= resources.keys() for template in templates.values())
    assert templates["emergency_information"].resources == ("emergency", "crisis")
    assert "9-1-1" in templates["emergency_information"].message
    assert "call or text 9-8-8" in templates["emergency_information"].message
