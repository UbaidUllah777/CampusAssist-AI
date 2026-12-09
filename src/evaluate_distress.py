"""Preregister, score and verify the frozen distress holdouts without fitting."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path

import joblib

from .distress_challenge import CHALLENGE_FREEZE, WORK, write_once
from .distress_classifier import GATE, LABEL_ORDER, QUESTION_MARKS, baseline_scores, metrics, threshold_labels
from .distress_data_preparation import DATASET, PRIVATE, ROOT, digest, json_bytes, read_dataset
from .distress_inference import MAX_MODEL_CHARACTERS, MAX_SEQUENCE_LENGTH, _cached_runtime, predict_positive_score
from .escalation import THRESHOLD, detect_distress, get_urgent_support, matches_support_phrase
from .train_distress import OUTPUT as MODEL_DIR, verify_experiment
from .verify_distress_escalation import FREEZE as ESCALATION_FREEZE, ORIGINAL_FREEZE, verify_rules

EVAL = PRIVATE / "phase4"
PROTOCOL = EVAL / "evaluation_protocol_v1.json"
ATTEMPT = EVAL / "attempt.log"
CHECKPOINTS = EVAL / "attempt_checkpoints"
PREDICTIONS = EVAL / "evaluation_predictions.json"
EVALUATION_FREEZE = EVAL / "evaluation_freeze.json"
ERROR_NOTES = EVAL / "error_notes.json"
ERROR_ANALYSIS = EVAL / "error_analysis.json"
ERROR_FREEZE = EVAL / "error_analysis_freeze.json"
REPORT = Path("reports/metrics/distress_final_evaluation.json")
MODEL_FREEZE = MODEL_DIR / "experiment_freeze.json"
BASELINE = MODEL_DIR / "tfidf_logreg.joblib"
CHALLENGE = WORK / "challenge_dataset.csv"
EXPECTED = {
    DATASET: "4caadc29110c40950d100a5895eadff0ed92abb0c4a85d624c74c3702691fff3",
    PRIVATE / "split_assignments.json": "cadb85c49cf916b13d22da0611cb1629a795c88fe87ce2efd7f39e52b29f7485",
    MODEL_FREEZE: "c36a4369f1d01f3be7480a4dae61bd94d74ecd1126d046d51f4030a91ecee234",
    MODEL_DIR / "distilbert_head.safetensors": "3d789962d70abe48b5982476e0cfd169b9938685b768fd37d78c28f9e754c253",
    BASELINE: "62ac700043723e99c4f8dc7071bac490eefe360319d572e8224c92d1d3f2cc08",
    CHALLENGE: "09b9b107fc3b02f158296b555ac277186389f3c73d4e183b05829118defb102a",
    CHALLENGE_FREEZE: "ca8e69e17597d6fbda0bcab81199c90514afae3662edfe825c32012e1c9058b2",
    ORIGINAL_FREEZE: "599837b6662f7ad5b6c6474b2d7a6ac324f5801ed05320401585140dfe03ddb1",
    ESCALATION_FREEZE: "cf4ba4897cd2ad17414e86668a906623b1a7f7722e59bfeed0f8905843099c18",
}
SOURCES = (
    "src/evaluate_distress.py", "src/distress_classifier.py", "src/distress_inference.py",
    "src/escalation.py", "src/distress_support.py", "src/distress_data_preparation.py",
    "src/distress_challenge.py", "src/train_distress.py", "src/verify_distress_escalation.py",
)
SYSTEMS = ("baseline", "distilbert", "keyword_only", "combined")
SUBSETS = {
    "positive_with_question_mark": "Label 1 and contains a recognized question mark",
    "negative_administrative_statement": "Label 0, administration category and no recognized question mark",
    "negation_or_quotation": "Category negation, quotation, or negation_with_signal",
    "ordinary_frustration": "Category frustration",
    "indirect_support": "Category indirect",
    "complex_administration": "Category administration",
}


def hashed_file(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check_inputs(root: Path, expected: dict[Path, str] = EXPECTED) -> dict:
    result = {}
    for path, approved in expected.items():
        actual = hashed_file(root / path)
        if actual != approved:
            raise ValueError(f"Unapproved input SHA-256: {path.as_posix()}")
        result[path.as_posix()] = actual
    return result


def original_holdout(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["split"] == "test"]


def _check_partition(rows: list[dict], split: str, size: int, groups: int) -> None:
    if (len(rows) != size or len({row["group_id"] for row in rows}) != groups
            or len({row["query_id"] for row in rows}) != size
            or Counter(row["distress_label"] for row in rows) != {0: size // 2, 1: size // 2}
            or any(row["split"] != split or row["example_origin"] != "synthetic"
                   or not any(c.isalnum() for c in row["text"]) for row in rows)):
        raise ValueError(f"Unexpected frozen {split} partition")


def read_partitions(root: Path) -> dict:
    original = original_holdout(read_dataset(root / DATASET))
    with (root / CHALLENGE).open(encoding="utf-8-sig", newline="") as handle:
        challenge = list(csv.DictReader(handle))
    annotation = json.loads((root / WORK / "challenge_provenance.json").read_bytes())
    for row in challenge:
        row["distress_label"] = int(row["distress_label"])
        item = annotation[row["group_id"]]
        if (item["query_id"], item["label"], item["origin"]) != (
            row["query_id"], row["distress_label"], row["example_origin"]
        ):
            raise ValueError("Challenge provenance disagrees with the frozen row")
        row["category"] = item["category"]
    _check_partition(original, "test", 56, 14)
    _check_partition(challenge, "challenge", 60, 60)
    return {"original": original, "challenge": challenge}


def check_experiment(root: Path) -> dict:
    fingerprints = check_inputs(root)
    seal = verify_experiment(root)
    verify_rules(root)
    frozen = json.loads((root / ESCALATION_FREEZE).read_bytes())["configuration"]
    if (seal["selected"]["model"], seal["selected"]["threshold"], seal["max_sequence_length"],
            seal["label_order"], frozen["version"]) != ("distilbert", 0.5, 40, [0, 1], "1.1"):
        raise ValueError("Unexpected approved evaluation settings")
    return fingerprints


def protocol_record(root: Path) -> dict:
    fingerprints = check_experiment(root)
    return {
        "version": 1, "fingerprints": fingerprints,
        "evaluation_source_sha256_normalized": {
            name: digest((root / name).read_text(encoding="utf-8-sig").encode("utf-8")) for name in SOURCES
        },
        "partitions": {"original": {"messages": 56, "groups": 14, "support": [28, 28]},
                       "challenge": {"messages": 60, "groups": 60, "support": [30, 30]}},
        "systems": {
            "baseline": "Trusted saved TF-IDF logistic regression, score >= 0.50",
            "distilbert": "Actual runtime model label, score >= 0.50, conditional on available score",
            "keyword_only": "Frozen phrase matcher on the full original message",
            "combined": "Actual Phase 3 detect_distress recommendation on all valid messages",
        },
        "label_order": list(LABEL_ORDER), "thresholds": {"baseline": 0.5, "distilbert": THRESHOLD},
        "reference_targets": GATE, "max_tokens_including_special_tokens": MAX_SEQUENCE_LENGTH,
        "coverage": "Available model scores divided by total messages; model-only metrics exclude null scores.",
        "unavailable": "Preserve null scores and record reason. Use full runtime recommendation for combined.",
        "parity": "For every scoreable message, compare the public result to the direct Phase 3 scalar runtime score "
                  "and inclusive threshold. No research-only batch transformer scores.",
        "metrics": "True rows and predicted columns in [0,1] order. Precision TP/(TP+FP), recall TP/(TP+FN), "
                   "specificity TN/(TN+FP), F-beta (1+beta^2)TP/((1+beta^2)TP+beta^2 FN+FP). "
                   "Macro F1 averages both labels. Undefined ratios are null. Targets apply to each scored denominator.",
        "shortcut_comparators": {
            "majority": "Predict label 0 after balanced original training tie",
            "question_mark": "Predict label 0 if any Phase 2 recognized question mark occurs, else label 1",
        },
        "paired_comparison": "Compare selected model and combined decisions on the identical scoreable rows; "
                             "negative overrides are recovered positives or additional false positives. "
                             "Report unavailable keyword matches and fallback without keyword separately.",
        "urgent_resources": "Count get_urgent_support activations as behavior only, without a clinical target.",
        "challenge_subsets": SUBSETS,
        "outputs": [path.as_posix() for path in (ATTEMPT, CHECKPOINTS, PREDICTIONS, REPORT, EVALUATION_FREEZE,
                                                  ERROR_NOTES, ERROR_ANALYSIS, ERROR_FREEZE)],
        "error_review": "Seal initial predictions and aggregates before reading errors. Review the union of "
                        "DistilBERT and combined false positives/negatives. Record observed fields, explicitly "
                        "hypothetical explanations and potential future checks. No model, threshold or rule changes.",
        "recovery": "On failure preserve attempt and partial files. Report the failure and isolate them before "
                    "any authorized restart with the identical protocol, inputs and code. No selective retries.",
    }


def punctuation(text: str) -> bool:
    return any(char in text for char in QUESTION_MARKS)


def unavailable_reason(text: str) -> str:
    if len(text) > MAX_MODEL_CHARACTERS:
        return "character_limit"
    try:
        from .distress_classifier import clean_text
        tokenizer = _cached_runtime().tokenizer
        if len(tokenizer(clean_text(text), truncation=False, verbose=False)["input_ids"]) > MAX_SEQUENCE_LENGTH:
            return "token_limit"
    except Exception:
        return "runtime_or_tokenizer_failure"
    return "runtime_or_tokenizer_failure"


def score_partition(rows: list[dict], baseline) -> list[dict]:
    scores = baseline_scores(baseline, [row["text"] for row in rows])
    labels = threshold_labels(scores, 0.5)
    results = []
    for row, score, label in zip(rows, scores, labels, strict=True):
        text = row["text"]
        result = detect_distress(text)
        direct = predict_positive_score(text) if result["score"] is not None else None
        if result["score"] is not None and (direct != result["score"] or result["label"] != int(direct >= THRESHOLD)):
            raise ValueError("Direct and public CPU scores disagree")
        keyword = matches_support_phrase(text)
        if keyword != result["keyword_match"]:
            raise ValueError("Public and keyword-only phrase signals disagree")
        results.append({
            **row, "baseline_score": float(score), "baseline_label": int(label),
            "distilbert_score": result["score"], "distilbert_label": result["label"],
            "unavailable_reason": unavailable_reason(text) if result["score"] is None else None,
            "keyword_only": int(keyword), "combined": int(result["recommend_escalation"]),
            "urgent_support": get_urgent_support(text) is not None,
        })
    return results


def _support(rows: list[dict]) -> list[int]:
    return [sum(row["distress_label"] == label for row in rows) for label in LABEL_ORDER]


def performance(rows: list[dict], prediction: str, *, model: bool = False) -> dict:
    scored = [row for row in rows if row[prediction] is not None]
    result = metrics([r["distress_label"] for r in scored], [r[prediction] for r in scored]) if scored else {
        **{name: None for name in ("accuracy", "precision", "recall", "f1", "f2", "macro_f1", "specificity",
                                  "false_negative_rate", "false_positive_rate")},
        "confusion_matrix": [[0, 0], [0, 0]], "support": [0, 0], "false_negatives": 0, "false_positives": 0,
    }
    return {
        **result, "messages": len(rows), "groups": len({r["group_id"] for r in rows}),
        "class_support": _support(rows), "metric_messages": len(scored),
        "metric_groups": len({r["group_id"] for r in scored}),
        "reference_targets_met": all(result[name] is not None and result[name] >= value for name, value in GATE.items()),
        "score_coverage": {"scored": len(scored), "unscored": len(rows) - len(scored),
                           "fraction": len(scored) / len(rows) if rows else None} if model else None,
    }


def four_systems(rows: list[dict]) -> dict:
    return {
        "baseline": performance(rows, "baseline_label", model=True),
        "distilbert": performance(rows, "distilbert_label", model=True),
        "keyword_only": performance(rows, "keyword_only"),
        "combined": performance(rows, "combined"),
    }


def contributions(rows: list[dict]) -> dict:
    scoreable = [r for r in rows if r["distilbert_label"] is not None]
    unavailable = [r for r in rows if r["distilbert_label"] is None]
    overrides = [r for r in rows if r["distilbert_label"] == 0 and r["keyword_only"]]
    return {
        "model_positive": sum(r["distilbert_label"] == 1 for r in rows),
        "model_negative": sum(r["distilbert_label"] == 0 for r in rows),
        "model_unavailable": len(unavailable), "unavailable_class_support": _support(unavailable),
        "unavailable_by_reason": dict(Counter(r["unavailable_reason"] for r in unavailable)),
        "keyword_matches": sum(r["keyword_only"] for r in rows),
        "negative_overrides": len(overrides), "recovered_positives": _support(overrides)[1],
        "additional_false_positives": _support(overrides)[0],
        "positive_without_keyword": sum(r["distilbert_label"] == 1 and not r["keyword_only"] for r in rows),
        "unavailable_with_keyword": sum(r["keyword_only"] for r in unavailable),
        "unavailable_fallback_without_keyword": sum(r["combined"] and not r["keyword_only"] for r in unavailable),
        "unavailable_referrals_total": sum(r["combined"] for r in unavailable),
        "remaining_missed_positives": sum(r["distress_label"] == 1 and not r["combined"] for r in rows),
        "urgent_resource_activations": sum(r["urgent_support"] for r in rows),
        "scoreable_paired": {
            "distilbert": performance(scoreable, "distilbert_label"), "combined": performance(scoreable, "combined"),
        },
        "score_parity_checked": len(scoreable),
    }


def challenge_subsets(rows: list[dict]) -> dict[str, list[dict]]:
    return {
        "positive_with_question_mark": [r for r in rows if r["distress_label"] == 1 and punctuation(r["text"])],
        "negative_administrative_statement": [
            r for r in rows if r["distress_label"] == 0 and r["category"] == "administration" and not punctuation(r["text"])
        ],
        "negation_or_quotation": [r for r in rows if r["category"] in {"negation", "quotation", "negation_with_signal"}],
        "ordinary_frustration": [r for r in rows if r["category"] == "frustration"],
        "indirect_support": [r for r in rows if r["category"] == "indirect"],
        "complex_administration": [r for r in rows if r["category"] == "administration"],
    }


def summarize(partitions: dict) -> dict:
    results = {}
    for name, rows in partitions.items():
        shortcuts = [{**r, "majority": 0, "question_mark": int(not punctuation(r["text"]))} for r in rows]
        results[name] = {
            "systems": four_systems(rows), "contributions": contributions(rows),
            "shortcuts": {rule: performance(shortcuts, rule) for rule in ("majority", "question_mark")},
            "mean_words_by_label": {
                label: sum(len(r["text"].split()) for r in rows if r["distress_label"] == label) / _support(rows)[label]
                for label in LABEL_ORDER
            },
        }
    results["challenge"]["subsets"] = {name: four_systems(rows) for name, rows in challenge_subsets(partitions["challenge"]).items()}
    return {"protocol_version": 1, "reference_targets": GATE, "partitions": results}


def _seal_outputs(root: Path, predictions: dict, protocol: bytes) -> None:
    payloads = {PREDICTIONS: json_bytes(predictions), REPORT: json_bytes(summarize(predictions))}
    for path, payload in payloads.items():
        write_once(root / path, payload)
    write_once(root / EVALUATION_FREEZE, json_bytes({
        "protocol_sha256": digest(protocol),
        "outputs": {path.as_posix(): digest(payload) for path, payload in payloads.items()},
    }))


def evaluate(root: Path = ROOT) -> None:
    if any((root / path).exists() for path in (ATTEMPT, CHECKPOINTS, PREDICTIONS, REPORT, EVALUATION_FREEZE)):
        raise ValueError("Evaluation already attempted; preserve evidence and use verify")
    protocol = (root / PROTOCOL).read_bytes()
    if protocol != json_bytes(protocol_record(root)):
        raise ValueError("Evaluation no longer matches the preregistered protocol")
    training_report = json.loads((root / MODEL_DIR / "validation.json").read_bytes())
    if training_report["models"]["baseline"]["operating_point"]["threshold"] != 0.5:
        raise ValueError("Unexpected approved baseline threshold")
    baseline_bytes = (root / BASELINE).read_bytes()
    if digest(baseline_bytes) != EXPECTED[BASELINE]:
        raise ValueError("Unapproved baseline before deserialization")
    with (root / ATTEMPT).open("x", encoding="utf-8") as log:
        log.write("Started evaluation after preregistration and confirmed integrity.\n")
        log.flush()
        try:
            partitions = read_partitions(root)
            baseline = joblib.load(BytesIO(baseline_bytes))
            predictions = {}
            (root / CHECKPOINTS).mkdir()
            for name, rows in partitions.items():
                predictions[name] = score_partition(rows, baseline)
                write_once(root / CHECKPOINTS / f"{name}.json", json_bytes(predictions[name]))
                log.write(f"Completed {name} partition: {len(rows)} rows.\n")
                log.flush()
            _seal_outputs(root, predictions, protocol)
        except Exception as exc:
            log.write(f"Failed before completion: {type(exc).__name__}.\n")
            raise
        log.write("Sealed private predictions and public aggregate outputs before error review.\n")


def verify_outputs(root: Path) -> dict:
    freeze = json.loads((root / EVALUATION_FREEZE).read_bytes())
    if set(freeze["outputs"]) != {PREDICTIONS.as_posix(), REPORT.as_posix()}:
        raise ValueError("Unexpected evaluation output inventory")
    check_inputs(root, {Path(name): sha for name, sha in freeze["outputs"].items()})
    check_inputs(root, {PROTOCOL: freeze["protocol_sha256"]})
    predictions = json.loads((root / PREDICTIONS).read_bytes())
    if json_bytes(summarize(predictions)) != (root / REPORT).read_bytes():
        raise ValueError("Frozen aggregate results did not reproduce from saved predictions")
    return predictions


def error_cases(partitions: dict) -> dict:
    cases = {}
    for name, rows in partitions.items():
        for row in rows:
            expected = row["distress_label"]
            errors = {
                system: "false_negative" if expected else "false_positive"
                for system, label in (("distilbert", row["distilbert_label"]), ("combined", row["combined"]))
                if label is not None and label != expected
            }
            if errors:
                cases[row["query_id"]] = {**row, "partition": name, "observed_errors": errors}
    return cases


def error_payload(predictions: dict, notes: dict) -> bytes:
    cases = error_cases(predictions)
    if set(cases) != set(notes) or any(
        set(note) != {"hypothesis", "future_check"} or not all(isinstance(v, str) and v.strip() for v in note.values())
        for note in notes.values()
    ):
        raise ValueError("Error notes must cover exactly each selected-model or combined error")
    return json_bytes({key: {**row, **notes[key]} for key, row in cases.items()})


def seal_errors(root: Path) -> None:
    cases = verify_outputs(root)
    notes = json.loads((root / ERROR_NOTES).read_bytes())
    payload = error_payload(cases, notes)
    write_once(root / ERROR_ANALYSIS, payload)
    write_once(root / ERROR_FREEZE, json_bytes({
        "notes_sha256": hashed_file(root / ERROR_NOTES), "analysis_sha256": digest(payload),
        "evaluation_freeze_sha256": hashed_file(root / EVALUATION_FREEZE),
    }))


def verify(root: Path = ROOT) -> None:
    if (root / PROTOCOL).read_bytes() != json_bytes(protocol_record(root)):
        raise ValueError("Frozen protocol differs from the current approved inputs")
    predictions = verify_outputs(root)
    if (root / ERROR_FREEZE).exists():
        seal = json.loads((root / ERROR_FREEZE).read_bytes())
        check_inputs(root, {ERROR_NOTES: seal["notes_sha256"], ERROR_ANALYSIS: seal["analysis_sha256"],
                            EVALUATION_FREEZE: seal["evaluation_freeze_sha256"]})
        if error_payload(predictions, json.loads((root / ERROR_NOTES).read_bytes())) != (root / ERROR_ANALYSIS).read_bytes():
            raise ValueError("Frozen private error analysis did not reproduce")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("protocol", "evaluate", "verify", "seal-errors"))
    command = parser.parse_args().command
    if command == "protocol":
        (ROOT / EVAL).mkdir(parents=True, exist_ok=True)
        write_once(ROOT / PROTOCOL, json_bytes(protocol_record(ROOT)))
        print("Evaluation protocol v1 sealed. No predictions produced.")
    elif command == "evaluate":
        evaluate()
        print("Both evaluation partitions scored and sealed separately.")
    elif command == "seal-errors":
        seal_errors(ROOT)
        print("Private error analysis sealed.")
    else:
        verify()
        print("Frozen evaluation verified from saved decisions. No predictions produced.")


if __name__ == "__main__":
    main()
