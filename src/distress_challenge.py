"""Freeze a separate synthetic challenge set without scoring any model."""
import csv
from io import StringIO
from itertools import combinations, product
import json
from pathlib import Path

from .distress_classifier import QUESTION_MARKS
from .distress_data_preparation import (
    DATASET, GUIDE, PRIVATE, ROOT, digest, duplicate_key, json_bytes, near_match, read_dataset, rebuild,
)

WORK = PRIVATE / "phase2"
SOURCE = WORK / "challenge_source.txt"
CHALLENGE_FREEZE = WORK / "challenge_freeze.json"
CHALLENGE_FILES = ("challenge_dataset.csv", "challenge_provenance.json", "challenge_audit.json")


def write_once(path: Path, data: bytes) -> None:
    """Allow an identical rerun while preserving every existing differing payload."""
    try:
        with path.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace differing frozen file: {path.name}") from None


def challenge_payloads(source: bytes, existing: list[dict]) -> dict[str, bytes]:
    rows, provenance = [], {}
    keys = set()
    for line in source.decode("utf-8-sig").splitlines():
        identifier, label, category, rationale, message = line.split("|")
        if not identifier.isascii() or not identifier.isdigit() or label not in ("0", "1"):
            raise ValueError("Invalid challenge scenario identifier or label")
        if not all(field.strip() for field in (category, rationale, message)):
            raise ValueError("Missing challenge annotation")
        group = f"challenge-g{int(identifier):03d}"
        query = f"distress-challenge-{int(identifier):03d}"
        key = duplicate_key(message)
        if not key or key in keys or group in provenance:
            raise ValueError("Duplicate or empty challenge scenario")
        keys.add(key)
        provenance[group] = {
            "query_id": query, "category": category, "label": int(label), "rationale": rationale,
            "origin": "synthetic", "generation_method": "Separately authored by Codex before model training",
            "review_status": "assistant annotated; independent human review pending",
            "group_boundary": "One message for this fictional situation.",
        }
        rows.append({"query_id": query, "text": message, "distress_label": int(label),
                     "example_origin": "synthetic", "group_id": group, "split": "challenge"})

    balance = {
        label: {"rows": sum(row["distress_label"] == label for row in rows),
                "with_question_mark": sum(row["distress_label"] == label and
                                          any(mark in row["text"] for mark in QUESTION_MARKS) for row in rows)}
        for label in (0, 1)
    }
    if any(totals != {"rows": 30, "with_question_mark": 15} for totals in balance.values()):
        raise ValueError("Challenge requires balanced classes and question-mark presence")
    def indexed(items: list[dict]) -> list[tuple[str, str, set[str]]]:
        result = []
        for row in items:
            key = duplicate_key(row["text"])
            result.append((row["query_id"], key, set(key.split())))
        return result

    challenge = indexed(rows)
    original = indexed(existing)
    for (a, left, left_words), (b, right, right_words) in product(challenge, original):
        if left == right or near_match(left, left_words, right, right_words):
            raise ValueError(f"Unresolved challenge overlap: {a} / {b}")
    for (a, left, left_words), (b, right, right_words) in combinations(challenge, 2):
        if near_match(left, left_words, right, right_words):
            raise ValueError(f"Unresolved challenge overlap: {a} / {b}")

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {
        "challenge_dataset.csv": output.getvalue().encode("utf-8"),
        "challenge_provenance.json": json_bytes(provenance),
        "challenge_audit.json": json_bytes({
            "groups": len(provenance), "balance": balance, "original_rows_checked": len(existing),
            "original_exact_pairs": 0, "original_near_pairs": 0,
            "internal_exact_pairs": 0, "internal_near_pairs": 0,
            "thresholds": {"token_set_jaccard": 0.60, "character_similarity": 0.86},
        }),
    }


def freeze_challenge(root: Path = ROOT) -> dict:
    rebuild(root, verify=True)
    source = (root / SOURCE).read_bytes()
    outputs = challenge_payloads(source, read_dataset(root / DATASET))
    record = {
        "source_sha256": digest(source), "original_dataset_sha256": digest((root / DATASET).read_bytes()),
        "guide_sha256": digest((root / GUIDE).read_bytes()),
        "files": {name: digest(data) for name, data in outputs.items()},
        "protocol": "Reserved for milestone 4. Excluded from feature fitting, threshold selection and model scoring.",
    }
    freeze = root / CHALLENGE_FREEZE
    if freeze.exists() and freeze.read_bytes() != json_bytes(record):
        raise ValueError("Challenge differs from the original freeze")
    for name, data in outputs.items():
        write_once(root / WORK / name, data)
    write_once(freeze, json_bytes(record))
    return record


def verify_challenge(root: Path = ROOT) -> dict:
    record = json.loads((root / CHALLENGE_FREEZE).read_bytes())
    checks = {name: digest((root / WORK / name).read_bytes()) for name in CHALLENGE_FILES}
    if (record["files"] != checks or record["source_sha256"] != digest((root / SOURCE).read_bytes())
            or record["original_dataset_sha256"] != digest((root / DATASET).read_bytes())
            or record["guide_sha256"] != digest((root / GUIDE).read_bytes())):
        raise ValueError("Challenge freeze hash mismatch")
    return record


if __name__ == "__main__":
    result = freeze_challenge()
    print("Challenge dataset frozen:", result["files"]["challenge_dataset.csv"])
