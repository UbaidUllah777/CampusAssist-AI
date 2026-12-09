"""Feature transforms, model definitions and score rules for binary distress."""
from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import torch
from torch import Tensor, nn

from .intent_classifier import tokenize
from .preprocessing import preprocess_text

LABEL_ORDER = (0, 1)
QUESTION_MARKS = "?？﹖؟"
PREPROCESSING = {
    "unicode": "NFC", "replace_with_space": QUESTION_MARKS,
    "whitespace": "collapse and strip",
    "preserve": "words, negation, contractions and other punctuation",
}
TRAINING = {
    "seed": 42, "cpu_threads": 2,
    "baseline": {"ngram_range": [1, 2], "sublinear_tf": True, "c": 1.0, "max_iter": 1000,
                 "solver": "lbfgs", "token_pattern": r"\b\w+(?:['’]\w+)*\b"},
    "distilbert": {"hidden_size": 768, "dropout": 0.2, "batch_size": 16, "learning_rate": 0.001,
                   "weight_decay": 0.01, "max_epochs": 30, "patience": 5, "optimizer": "AdamW",
                   "loss": "cross_entropy", "representation": "first token"},
}
THRESHOLDS = tuple(i / 20 for i in range(1, 20))
GATE = {"recall": 0.85, "specificity": 0.70}


def clean_text(text: str) -> str:
    return preprocess_text(text.translate(str.maketrans(QUESTION_MARKS, " " * len(QUESTION_MARKS))))


def baseline_text(text: str) -> str:
    return clean_text(text).lower()


def baseline_pipeline() -> Pipeline:
    options = TRAINING["baseline"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=baseline_text, lowercase=False,
                                   ngram_range=tuple(options["ngram_range"]),
                                   token_pattern=options["token_pattern"], sublinear_tf=options["sublinear_tf"])),
        ("logreg", LogisticRegression(C=options["c"], max_iter=options["max_iter"],
                                      solver=options["solver"], random_state=TRAINING["seed"])),
    ])


def baseline_scores(model: Pipeline, texts: Sequence[str]) -> np.ndarray:
    if tuple(model.classes_) != LABEL_ORDER:
        raise ValueError("Unexpected baseline class order")
    return validate_scores(model.predict_proba(texts)[:, 1])


class FrozenDistressEncoder(nn.Module):
    def __init__(self, encoder: nn.Module, *, hidden_size: int = 768, dropout: float = 0.2):
        super().__init__()
        if encoder.config.dim != hidden_size:
            raise ValueError("Unexpected encoder dimension")
        self.encoder = encoder.cpu().requires_grad_(False)
        self.encoder.eval()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, len(LABEL_ORDER)))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def features(self, tokenizer, texts: Sequence[str], max_length: int, batch_size: int) -> Tensor:
        cleaned = [clean_text(text) for text in texts]
        return torch.cat([
            self.encoder(**tokenize(tokenizer, cleaned[start:start + batch_size], max_length))
            .last_hidden_state[:, 0, :]
            for start in range(0, len(cleaned), batch_size)
        ])


def validate_scores(values) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid positive-class probabilities")
    return scores


def positive_scores(logits: Tensor) -> np.ndarray:
    if logits.ndim != 2 or logits.shape[1] != len(LABEL_ORDER):
        raise ValueError("Expected two logits per message")
    return validate_scores(logits.detach().softmax(dim=1)[:, 1].cpu().numpy())


def threshold_labels(scores, cutoff: float) -> np.ndarray:
    if not 0 <= cutoff <= 1:
        raise ValueError("Invalid threshold")
    return (validate_scores(scores) >= cutoff).astype(int)


def metrics(expected, predicted) -> dict:
    expected, predicted = np.asarray(expected), np.asarray(predicted)
    if (expected.ndim != 1 or expected.shape != predicted.shape or not expected.size
            or not np.isin(expected, LABEL_ORDER).all() or not np.isin(predicted, LABEL_ORDER).all()):
        raise ValueError("Expected aligned nonempty binary labels")
    tn = int(np.sum((expected == 0) & (predicted == 0)))
    fp = int(np.sum((expected == 0) & (predicted == 1)))
    fn = int(np.sum((expected == 1) & (predicted == 0)))
    tp = int(np.sum((expected == 1) & (predicted == 1)))
    def ratio(num: int, den: int) -> float | None:
        return num / den if den else None
    negative_f1 = ratio(2 * tn, 2 * tn + fp + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "accuracy": (tn + tp) / len(expected), "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn), "f1": f1, "f2": ratio(5 * tp, 5 * tp + 4 * fn + fp),
        "macro_f1": (negative_f1 + f1) / 2 if negative_f1 is not None and f1 is not None else None,
        "specificity": ratio(tn, tn + fp), "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": [tn + fp, fn + tp], "false_negatives": fn, "false_positives": fp,
        "false_negative_rate": ratio(fn, tp + fn), "false_positive_rate": ratio(fp, tn + fp),
    }


def select_configuration(expected, scores_by_model: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    if set(np.unique(expected)) != set(LABEL_ORDER):
        raise ValueError("Selection requires both validation classes")
    grid = []
    for model in sorted(scores_by_model):
        for cutoff in THRESHOLDS:
            predicted = threshold_labels(scores_by_model[model], cutoff)
            values = metrics(expected, predicted)
            nondegenerate = len(np.unique(predicted)) == len(LABEL_ORDER)
            qualifies = nondegenerate and all(values[name] >= target for name, target in GATE.items())
            grid.append({"model": model, "threshold": cutoff, "validation": values,
                         "nondegenerate": nondegenerate, "passes_gate": qualifies})
    candidates = [item for item in grid if item["nondegenerate"]]
    if not candidates:
        return {"model": None, "threshold": None, "passes_gate": False}, grid

    def rank(item: dict) -> tuple:
        m = item["validation"]
        threshold = Decimal(str(item["threshold"]))
        return (item["passes_gate"], m["f2"], m["macro_f1"], m["recall"], m["specificity"],
                -abs(threshold - Decimal("0.5")), threshold, item["model"] == "distilbert")

    return max(candidates, key=rank), grid
