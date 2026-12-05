"""CPU intent inference using locally generated Phase 3 artifacts."""

import argparse
from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from numpy.typing import NDArray
from safetensors.torch import load_file
from sklearn.pipeline import Pipeline
import torch

from .data_preparation import LABELS
from .intent_classifier import (
    BASELINE_FILE, HEAD_FILE, LABEL_FILE, LABEL_MAPPING, MODEL_DIR, MODEL_METADATA, SNAPSHOT_FILES,
    THRESHOLD_FILE, TRAINING_CONFIG, FrozenDistilBertIntent, file_sha256, load_pretrained,
    pretrained_snapshot, tokenize,
)
from .preprocessing import preprocess_text


class IntentResult(TypedDict):
    intent: str | None
    score: float | None
    recommend_fallback: bool


def fallback() -> IntentResult:
    """Return a safe response for empty inputs or unavailable inference."""
    return {"intent": None, "score": None, "recommend_fallback": True}


def clean_input(text: object) -> str:
    """Validate caller input without recording its contents."""
    return preprocess_text(text) if isinstance(text, str) else ""


class IntentPredictor:
    """Reuse a single loaded CPU classifier and its validation threshold."""

    def __init__(self, probability_function: Callable[[str], NDArray], threshold: float) -> None:
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        self._probabilities = probability_function
        self.threshold = float(threshold)

    @classmethod
    def load(cls, directory: Path = MODEL_DIR, *, model_kind: str | None = None) -> "IntentPredictor":
        """Load a trusted project artifact generated locally by the training command."""
        meta = json.loads((directory / MODEL_METADATA).read_bytes())
        names = {BASELINE_FILE, HEAD_FILE, LABEL_FILE, THRESHOLD_FILE, TRAINING_CONFIG}
        checksums = meta["artifact_sha256"]
        if meta["format_version"] != 1 or meta["device"] != "cpu" or set(checksums) != names:
            raise ValueError("Incompatible intent artifact manifest")
        if any(file_sha256(directory / name) != checksum for name, checksum in checksums.items()):
            raise ValueError("Intent artifact checksum mismatch")
        if json.loads((directory / LABEL_FILE).read_bytes()) != LABEL_MAPPING:
            raise ValueError("Incompatible intent label mapping")
        selection = json.loads((directory / THRESHOLD_FILE).read_bytes())
        if selection["model"] != meta["selected_model"] or selection["threshold"] != selection["by_model"][selection["model"]]:
            raise ValueError("Inconsistent intent model selection")
        kind = model_kind if model_kind is not None else selection["model"]
        threshold = selection["by_model"][kind]
        expected_versions = meta["package_versions"]
        if kind == "baseline":
            for dependency in ("numpy", "scipy", "scikit-learn", "joblib"):
                if version(dependency) != expected_versions[dependency]:
                    raise ValueError("Incompatible TF-IDF runtime")
            # Only read the project-generated, trusted local joblib artifact.
            baseline = joblib.load(directory / BASELINE_FILE)
            if not isinstance(baseline, Pipeline) or baseline.classes_.tolist() != list(range(len(LABELS))):
                raise ValueError("Incompatible TF-IDF classifier")
            return cls(lambda text: baseline.predict_proba([text])[0], threshold)
        if kind != "distilbert":
            raise ValueError("Unknown intent model")

        for dependency in ("torch", "transformers", "safetensors"):
            if version(dependency) != expected_versions[dependency]:
                raise ValueError("Incompatible DistilBERT runtime")
        config = json.loads((directory / TRAINING_CONFIG).read_bytes())["transformer"]
        if (config["model_id"], config["revision"]) != (meta["encoder_model_id"], meta["encoder_revision"]):
            raise ValueError("Inconsistent pretrained model configuration")
        snapshot = pretrained_snapshot(config["model_id"], config["revision"])
        if meta["tokenizer_revision"] != snapshot.name or {
            name: file_sha256(snapshot / name) for name in SNAPSHOT_FILES
        } != meta["snapshot_sha256"]:
            raise ValueError("Incompatible cached tokenizer or encoder")
        if json.loads((snapshot / "config.json").read_bytes()) != meta["encoder_config"]:
            raise ValueError("Incompatible encoder configuration")
        encoder, tokenizer = load_pretrained(snapshot)
        max_length = config["max_length"]
        if not isinstance(max_length, int) or not 2 <= max_length <= encoder.config.max_position_embeddings:
            raise ValueError("Incompatible tokenizer length")
        model = FrozenDistilBertIntent(encoder, config["dropout"])
        model.head.load_state_dict(load_file(directory / HEAD_FILE, device="cpu"), strict=True)
        model.eval()

        @torch.inference_mode()
        def probabilities(text: str) -> NDArray:
            return model(**tokenize(tokenizer, [text], max_length)).softmax(dim=1)[0].cpu().numpy()

        return cls(probabilities, threshold)

    def class_scores(self, text: object) -> NDArray:
        """Return scores in frozen label order for strict callers such as evaluation."""
        cleaned = clean_input(text)
        if not cleaned:
            raise ValueError("Intent scoring requires nonblank text")
        scores = self._probabilities(cleaned)
        if scores.shape != (len(LABELS),) or not np.isfinite(scores).all() or (
            (scores < 0).any() or (scores > 1).any() or not np.isclose(scores.sum(), 1)
        ):
            raise ValueError("Invalid intent class scores")
        return scores

    def predict_intent(self, text: object) -> IntentResult:
        """Return label, top score and whether the caller should fall back."""
        try:
            scores = self.class_scores(text)
            index = int(scores.argmax())
            score = float(scores[index])
            return {"intent": LABELS[index], "score": score, "recommend_fallback": score < self.threshold}
        except Exception:
            # The caller receives no model exception, paths or submitted text.
            return fallback()


@lru_cache(maxsize=2)
def _predictor(model_kind: str | None = None) -> IntentPredictor:
    return IntentPredictor.load(model_kind=model_kind)


def predict_intent(text: object) -> IntentResult:
    """Application-facing prediction using the validation-selected local model."""
    try:
        if not clean_input(text):
            return fallback()
        return _predictor().predict_intent(text)
    except Exception:
        return fallback()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("text")
    cli.add_argument("--model", choices=("baseline", "distilbert"))
    args = cli.parse_args()
    try:
        result = _predictor(args.model).predict_intent(args.text) if args.model else predict_intent(args.text)
    except Exception:
        result = fallback()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
