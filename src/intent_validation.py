"""Aggregate classification and validation-only fallback metrics."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .data_preparation import LABELS


def classification_metrics(expected: Sequence[int], predicted: Sequence[int]) -> dict:
    """Report all fixed labels, including zero predicted support."""
    labels = list(range(len(LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=labels, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]),
                    "f1": float(f1[index]), "support": int(support[index])}
            for index, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


def fallback_metrics(in_scope: NDArray, expected: Sequence[int], unsupported: NDArray,
                     case_types: Sequence[str], threshold: float) -> dict:
    """Count accepted and rejected validation rows and handle empty acceptance."""
    # Compare the same Python-float precision used by the application result.
    accepted_mask = in_scope.max(axis=1).astype(np.float64) >= threshold
    correct_mask = in_scope.argmax(axis=1) == np.asarray(expected)
    accepted = int(accepted_mask.sum())
    correct_accepted = int((accepted_mask & correct_mask).sum())
    supported_total = len(expected)
    rejected_mask = unsupported.max(axis=1).astype(np.float64) < threshold

    def unsupported_counts(mask: NDArray) -> dict:
        total, rejected = len(mask), int(mask.sum())
        return {"total": total, "rejected": rejected, "accepted": total - rejected,
                "rejection_rate": rejected / total if total else None,
                "false_acceptance_rate": (total - rejected) / total if total else None}

    cases = np.asarray(case_types)
    outside = unsupported_counts(rejected_mask)
    correct_accepted_rate = correct_accepted / supported_total
    return {
        "threshold": threshold,
        "objective": (correct_accepted_rate + outside["rejection_rate"]) / 2,
        "in_scope": {
            "total": supported_total, "accepted": accepted, "rejected": supported_total - accepted,
            "correct_and_accepted": correct_accepted, "coverage": accepted / supported_total,
            "accuracy_among_accepted": correct_accepted / accepted if accepted else None,
            "correct_and_accepted_proportion": correct_accepted_rate,
            "rejection_rate": (supported_total - accepted) / supported_total,
        },
        "unsupported": outside,
        "by_case_type": {
            case: unsupported_counts(rejected_mask[cases == case]) for case in ("ambiguous", "out_of_scope")
        },
    }


def select_threshold(in_scope: NDArray, expected: Sequence[int], unsupported: NDArray,
                     case_types: Sequence[str], step_percent: int) -> tuple[dict, list[dict]]:
    """Maximize balanced correct acceptance and unsupported rejection on validation."""
    if step_percent < 1 or 100 % step_percent:
        raise ValueError("Threshold step must divide 100")
    sweep = [fallback_metrics(in_scope, expected, unsupported, case_types, percent / 100)
             for percent in range(0, 101, step_percent)]
    selected = max(sweep, key=lambda item: (item["objective"], item["in_scope"]["coverage"], item["threshold"]))
    return selected, sweep
