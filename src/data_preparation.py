"""Build the local Phase 2 datasets from reviewed, versioned inputs."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
from difflib import SequenceMatcher
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import random
import re
from typing import Any

from pypdf import PdfReader

from .preprocessing import duplicate_key


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = (
    "financial_aid_awards", "tuition_payments", "refunds_withdrawals",
    "course_registration", "timetable_access", "student_portal_access",
)
DEFERRED_FAQ_LABEL = "student_records_requests"
FAQ_FIELDS = (
    "faq_id", "question", "answer", "intent", "source_document", "source_page",
    "source_url", "verification_status", "verified_on",
)
INTENT_FIELDS = ("query_id", "text", "intent", "source_faq_id", "group_id", "example_origin", "split")
FALLBACK_FIELDS = ("query_id", "text", "case_type", "group_id", "example_origin", "split")
ORIGINS = {"faq_source", "team_paraphrase", "team_authored", "synthetic"}
FALLBACK_TYPES = {"ambiguous", "out_of_scope"}
INTENT_RATIOS = {"train": 70, "validation": 15, "test": 15}
FALLBACK_RATIOS = {"validation": 50, "test": 50}
Row = dict[str, str]


def digest(data: bytes) -> str:
    """Return the SHA-256 digest of serialized input or output bytes."""
    return sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    """Serialize JSON with portable line endings and stable ordering."""
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def csv_bytes(rows: list[Row], fields: tuple[str, ...]) -> bytes:
    """Export UTF-8 CSV with consistent headers and line endings."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def read_csv(path: Path, fields: tuple[str, ...]) -> list[Row]:
    """Load data with exact schema and preserve identifiers as strings."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Unexpected CSV headers in {path.name}")
        rows = list(reader)
    validate_rows(rows, fields, "faq_id" if fields == FAQ_FIELDS else "query_id")
    return rows


def validate_rows(rows: list[Row], fields: tuple[str, ...], id_field: str) -> None:
    """Check structural validity, string values and unique IDs."""
    if not rows:
        raise ValueError("Dataset is empty")
    seen = set()
    for number, row in enumerate(rows, 1):
        if set(row) != set(fields) or any(not isinstance(value, str) for value in row.values()):
            raise ValueError(f"Invalid schema or value type in row {number}")
        identifier = row[id_field]
        if not re.fullmatch(r"[a-z]+-[0-9]{3,}(?:-[0-9]{2,})?", identifier):
            raise ValueError(f"Missing or invalid {id_field} in row {number}")
        if identifier in seen:
            raise ValueError(f"Duplicate {id_field}: {identifier}")
        seen.add(identifier)


def validate_faqs(rows: list[Row], page_counts: Mapping[str, int]) -> None:
    """Check the historical seed, including source identity and page range."""
    validate_rows(rows, FAQ_FIELDS, "faq_id")
    questions = set()
    for row in rows:
        faq_id = row["faq_id"]
        question = duplicate_key(row["question"])
        if not faq_id.startswith("faq-") or not question or not row["answer"].strip():
            raise ValueError(f"Invalid or missing FAQ fields: {faq_id}")
        if question in questions:
            raise ValueError(f"Duplicate canonical question: {faq_id}")
        questions.add(question)
        if row["intent"] not in (*LABELS, DEFERRED_FAQ_LABEL):
            raise ValueError(f"Invalid FAQ label: {faq_id}")
        page = row["source_page"]
        if not re.fullmatch(r"[1-9][0-9]*", page) or int(page) > page_counts.get(row["source_document"], 0):
            raise ValueError(f"Invalid FAQ source reference: {faq_id}")
        if row["verification_status"] not in {"historical_unverified", "conflicting"}:
            raise ValueError(f"Invalid historical verification status: {faq_id}")
        if row["source_url"] or row["verified_on"]:
            raise ValueError(f"Historical source has current verification fields: {faq_id}")


def validate_queries(rows: list[Row], faqs: Mapping[str, Row], *, fallback: bool = False) -> None:
    """Validate labels, origins, FAQ links, duplicates and group isolation."""
    fields = FALLBACK_FIELDS if fallback else INTENT_FIELDS
    label_field = "case_type" if fallback else "intent"
    labels = FALLBACK_TYPES if fallback else LABELS
    splits = FALLBACK_RATIOS if fallback else INTENT_RATIOS
    prefix = "fallback-" if fallback else "intent-"
    validate_rows(rows, fields, "query_id")
    seen_text: dict[str, Row] = {}
    groups: dict[str, tuple[str, str]] = {}
    for row in rows:
        identifier = row["query_id"]
        label, group, split = row[label_field], row["group_id"], row["split"]
        if not identifier.startswith(prefix) or not group or split not in splits:
            raise ValueError(f"Invalid ID, group or split: {identifier}")
        if label not in labels:
            raise ValueError(f"Invalid {label_field}: {identifier}")
        origin = row["example_origin"]
        if origin not in ({"synthetic"} if fallback else ORIGINS):
            raise ValueError(f"Invalid origin: {identifier}")
        source = row.get("source_faq_id", "")
        if source:
            faq = faqs.get(source)
            if faq is None or group != source or label != faq["intent"]:
                raise ValueError(f"Invalid FAQ reference, group or label: {identifier}")
            if origin == "team_authored" or (origin == "faq_source" and row["text"] != faq["question"]):
                raise ValueError(f"Invalid FAQ provenance: {identifier}")
        elif not re.fullmatch(r"fallback-[0-9]{3,}" if fallback else r"scenario-[0-9]{3,}", group):
            raise ValueError(f"Invalid independent group: {identifier}")
        elif origin in {"faq_source", "team_paraphrase"}:
            raise ValueError(f"Missing FAQ reference: {identifier}")

        key = duplicate_key(row["text"])
        if not key:
            raise ValueError(f"Missing query text: {identifier}")
        previous = seen_text.get(key)
        if previous:
            if previous[label_field] != label:
                raise ValueError(f"Conflicting labels for normalized query: {identifier}")
            if previous["split"] != split:
                raise ValueError(f"Normalized text leakage across splits: {identifier}")
            raise ValueError(f"Duplicate normalized query: {identifier}")
        seen_text[key] = row
        if groups.setdefault(group, (label, split)) != (label, split):
            raise ValueError(f"Group crosses labels or splits: {group}")


def read_faq_documents(recipe: dict, source_dir: Path) -> dict[str, list[list[str]]]:
    """Extract numbered nonblank lines from the pinned PDFs with pypdf."""
    documents = {}
    for source in recipe["sources"]:
        filename = source["filename"]
        if Path(filename).name != filename or filename in documents:
            raise ValueError("Invalid or duplicate FAQ source filename")
        data = (source_dir / filename).read_bytes()
        if digest(data) != source["sha256"]:
            raise ValueError(f"Source checksum differs from the reviewed edition: {filename}")
        pages = PdfReader(io.BytesIO(data)).pages
        if len(pages) != source["page_count"]:
            raise ValueError(f"Source page count differs: {filename}")
        documents[filename] = [
            [line.strip() for line in page.extract_text().splitlines() if line.strip()]
            for page in pages
        ]
    return documents


def extract_faqs(recipe: dict, source_dir: Path) -> tuple[list[Row], dict]:
    """Apply the reviewed line spans and preserve alternate FAQ evidence."""
    documents = read_faq_documents(recipe, source_dir)
    used_lines: dict[str, set[tuple[int, int]]] = defaultdict(set)
    original_counts: Counter = Counter()

    def read_span(filename: str, span: list[int]) -> str:
        page, start, end = span
        if filename not in documents or not 1 <= page <= len(documents[filename]):
            raise ValueError(f"Invalid reviewed page: {filename}, {page}")
        lines = documents[filename][page - 1]
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"Invalid reviewed line range: {filename}, {span}")
        coordinates = {(page, index) for index in range(start, end + 1)}
        if used_lines[filename] & coordinates:
            raise ValueError(f"Repeated FAQ extraction span: {filename}, {span}")
        used_lines[filename].update(coordinates)
        return " ".join(lines[start - 1:end])

    rows, evidence = [], {}
    for entry in recipe["faqs"]:
        faq_id = entry["faq_id"]
        variants = []
        for variant in entry["references"]:
            filename = variant["source_document"]
            question = read_span(filename, variant["question"])
            answer = " ".join(read_span(filename, span) for span in variant["answer"])
            variants.append({**variant, "question_text": question, "answer_text": answer})
            original_counts[filename] += 1
        primary = variants[0]
        conflict = entry.get("conflict")
        rows.append({
            "faq_id": faq_id, "intent": entry["intent"], "question": primary["question_text"],
            "answer": primary["answer_text"], "source_document": primary["source_document"],
            "source_page": str(primary["question"][0]), "source_url": "", "verified_on": "",
            "verification_status": "conflicting" if conflict else "historical_unverified",
        })
        evidence[faq_id] = {"references": variants, "conflict": conflict, "review_note": entry.get("note")}
    validate_faqs(rows, {name: len(pages) for name, pages in documents.items()})
    manifest = {
        "sources": recipe["sources"], "extraction_notes": recipe["extraction_notes"],
        "original_counts": dict(original_counts), "faq_evidence": evidence,
    }
    return rows, manifest


def assign_groups(rows: list[Row], label_field: str, ratios: Mapping[str, int]) -> dict[str, str]:
    """Allocate whole groups per class and balance rows within the group quotas."""
    grouped_labels = {}
    by_label: dict[str, set[str]] = defaultdict(set)
    seen_splits: Counter = Counter()
    seen_row_splits: Counter = Counter()
    group_sizes = Counter(row["group_id"] for row in rows)
    for row in rows:
        group, label = row["group_id"], row[label_field]
        if grouped_labels.setdefault(group, label) != label:
            raise ValueError(f"Group has conflicting labels: {group}")
        by_label[label].add(group)

    rng, assignments = random.Random(SEED), {}
    for label, groups in sorted(by_label.items()):
        count = len(groups)
        if count < len(ratios):
            raise ValueError(f"Insufficient independent groups for {label}: {count}")
        quotas = dict.fromkeys(ratios, 1)
        for _ in range(count - len(ratios)):
            split = max(ratios, key=lambda name: (count * ratios[name] - 100 * quotas[name],
                                                  -seen_splits[name] / ratios[name]))
            quotas[split] += 1
        ordered_groups = sorted(groups)
        slots = [split for split, quota in quotas.items() for _ in range(quota)]
        label_rows = sum(group_sizes[group] for group in groups)
        best_error = (float("inf"), float("inf"))
        best_assignment = {}
        best_counts: Counter = Counter()
        for _ in range(64):
            rng.shuffle(ordered_groups)
            candidate = dict(zip(ordered_groups, slots, strict=True))
            counts: Counter = Counter()
            for group, split in candidate.items():
                counts[split] += group_sizes[group]
            error = (
                sum(abs(100 * counts[split] - label_rows * ratios[split]) for split in ratios),
                sum(abs(100 * (seen_row_splits[split] + counts[split])
                        - (seen_row_splits.total() + label_rows) * ratios[split]) for split in ratios),
            )
            if error < best_error:
                best_error, best_assignment, best_counts = error, candidate, counts
        assignments.update(best_assignment)
        seen_splits.update(quotas)
        seen_row_splits.update(best_counts)
    return assignments


def near_duplicate_pairs(rows: list[Row]) -> set[tuple[str, str]]:
    """Flag cross-group lexical similarities for a recorded manual review."""
    queries = [(row["group_id"], duplicate_key(row["text"])) for row in rows]
    candidates = set()
    for (first, left), (second, right) in combinations(queries, 2):
        if first == second:
            continue
        left_words, right_words = set(left.split()), set(right.split())
        overlap = len(left_words & right_words) / max(1, len(left_words | right_words))
        if overlap >= 0.60 or SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.86:
            candidates.add(tuple(sorted((first, second))))
    return candidates


def validate_corpus(
    intents: list[Row], fallback: list[Row], faqs: Mapping[str, Row], reviews: list[dict],
) -> set[tuple[str, str]]:
    """Check closed-set coverage, fallback isolation and reviewed candidate pairs."""
    validate_queries(intents, faqs)
    validate_queries(fallback, {}, fallback=True)
    for rows, label, labels, splits in (
        (intents, "intent", LABELS, INTENT_RATIOS),
        (fallback, "case_type", FALLBACK_TYPES, FALLBACK_RATIOS),
    ):
        if {(row[label], row["split"]) for row in rows} != {(value, split) for value in labels for split in splits}:
            raise ValueError("Each class or fallback case type must occur in every applicable split")
    if {duplicate_key(row["text"]) for row in intents} & {duplicate_key(row["text"]) for row in fallback}:
        raise ValueError("Normalized text overlap between intent and fallback sets")

    candidates = near_duplicate_pairs(intents + fallback)
    reviewed = {}
    for review in reviews:
        groups = tuple(sorted(review["groups"]))
        if len(groups) != 2 or groups[0] == groups[1] or groups in reviewed or not review["reason"].strip():
            raise ValueError("Invalid or duplicate near-duplicate review")
        reviewed[groups] = review["reason"]
    if candidates != set(reviewed):
        missing, stale = sorted(candidates - set(reviewed)), sorted(set(reviewed) - candidates)
        raise ValueError(f"Near-duplicate reviews differ. Missing: {missing}. Stale: {stale}.")
    return candidates


def create_query_rows(curated: dict, faqs: Mapping[str, Row], *, fallback: bool = False) -> list[Row]:
    """Expand stable, individually curated variants and extract original questions."""
    rows = []
    for example in curated["examples"]:
        group = example["group_id"]
        common = {"group_id": group}
        if fallback:
            common["case_type"] = example["case_type"]
        else:
            source = example.get("source_faq_id", "")
            common.update(intent=example["intent"], source_faq_id=source)
        text = example.get("text", "")
        if example["example_origin"] == "faq_source":
            if fallback or not source or source not in faqs or text:
                raise ValueError(f"Invalid original FAQ binding: {example['query_id']}")
            text = faqs[source]["question"]
        rows.append({
            **common, "query_id": example["query_id"], "text": text,
            "example_origin": example["example_origin"],
        })
    return sorted(rows, key=lambda row: row["query_id"])


def summarize(intents: list[Row], fallback: list[Row], faqs: list[Row], manifest: dict) -> dict:
    """Build aggregate counts without including individual student or source text."""
    return {
        "original_faqs_by_source": manifest["original_counts"],
        "canonical_faqs": len(faqs),
        "canonical_faqs_by_intent": dict(Counter(row["intent"] for row in faqs)),
        "canonical_faqs_by_primary_source": dict(Counter(row["source_document"] for row in faqs)),
        "faq_status_counts": dict(Counter(row["verification_status"] for row in faqs)),
        "origins": dict(Counter(row["example_origin"] for row in intents)),
        "intent_rows": len(intents), "intent_groups": len({row["group_id"] for row in intents}),
        "fallback_rows": len(fallback), "fallback_groups": len({row["group_id"] for row in fallback}),
        "fallback_case_counts": dict(Counter(row["case_type"] for row in fallback)),
        "label_mapping": {label: index for index, label in enumerate(LABELS)},
        "split_seed": SEED, "intent_target_percent": INTENT_RATIOS,
        "intent_splits": {
            split: {
                "rows": sum(row["split"] == split for row in intents),
                "row_percent": round(100 * sum(row["split"] == split for row in intents) / len(intents), 2),
                "groups": len({row["group_id"] for row in intents if row["split"] == split}),
            }
            for split in INTENT_RATIOS
        },
        "by_label": {
            label: {
                "rows": sum(row["intent"] == label for row in intents),
                "groups": len({row["group_id"] for row in intents if row["intent"] == label}),
                "split_rows": dict(Counter(row["split"] for row in intents if row["intent"] == label)),
                "split_groups": {
                    split: len({row["group_id"] for row in intents if row["intent"] == label and row["split"] == split})
                    for split in INTENT_RATIOS
                },
            }
            for label in LABELS
        },
        "fallback_splits": {
            split: {
                "rows": sum(row["split"] == split for row in fallback),
                "groups": len({row["group_id"] for row in fallback if row["split"] == split}),
                "by_case": dict(Counter(row["case_type"] for row in fallback if row["split"] == split)),
            }
            for split in FALLBACK_RATIOS
        },
    }


def prepare(source_dir: Path, curated_dir: Path, processed_dir: Path, audit_dir: Path,
            metrics_path: Path, *, freeze: bool = False) -> dict:
    """Validate curated inputs and export artifacts bound to a frozen split."""
    input_names = ("faq_recipe.json", "intent_examples.json", "fallback_examples.json", "near_duplicate_reviews.json")
    input_bytes = {name: (curated_dir / name).read_bytes() for name in input_names}
    recipe, curated_intent, curated_fallback, reviews = (json.loads(input_bytes[name]) for name in input_names)
    seed, manifest = extract_faqs(recipe, source_dir)
    faqs = {row["faq_id"]: row for row in seed}
    intents = create_query_rows(curated_intent, faqs)
    fallback = create_query_rows(curated_fallback, faqs, fallback=True)
    intent_assignments = assign_groups(intents, "intent", INTENT_RATIOS)
    fallback_assignments = assign_groups(fallback, "case_type", FALLBACK_RATIOS)
    for rows, assignments in ((intents, intent_assignments), (fallback, fallback_assignments)):
        for row in rows:
            row["split"] = assignments[row["group_id"]]
    candidates = validate_corpus(intents, fallback, faqs, reviews)
    outputs = {
        "faq_seed.csv": csv_bytes(seed, FAQ_FIELDS),
        "intent_dataset.csv": csv_bytes(intents, INTENT_FIELDS),
        "fallback_evaluation.csv": csv_bytes(fallback, FALLBACK_FIELDS),
    }
    frozen = {
        "seed": SEED, "intent_groups": intent_assignments, "fallback_groups": fallback_assignments,
        "input_sha256": {name: digest(data) for name, data in input_bytes.items()},
        "dataset_sha256": {name: digest(data) for name, data in outputs.items()},
    }
    frozen_path = curated_dir / "frozen_splits.json"
    if freeze:
        with frozen_path.open("xb") as handle:
            handle.write(json_bytes(frozen))
    elif json.loads(frozen_path.read_bytes()) != frozen:
        raise ValueError("Inputs, dataset bytes or group assignments differ from the frozen split")

    summary = summarize(intents, fallback, seed, manifest)
    summary.update(
        dataset_sha256=frozen["dataset_sha256"],
        split_sha256=digest(json_bytes({"intent": intent_assignments, "fallback": fallback_assignments})),
        validation={"duplicate_normalized_queries": 0, "conflicting_labels": 0,
                    "group_overlap": 0, "text_overlap": 0, "invalid_faq_references": 0,
                    "reviewed_near_duplicate_group_pairs": len(candidates)},
    )
    manifest.update({"intent_provenance": curated_intent["provenance"],
                     "fallback_provenance": curated_fallback["provenance"], "near_duplicate_reviews": reviews,
                     "input_sha256": frozen["input_sha256"]})
    staged_outputs = {
        **{processed_dir / name: content for name, content in outputs.items()},
        audit_dir / "source_manifest.json": json_bytes(manifest),
        audit_dir / "group_assignments.json": json_bytes({"intent": intent_assignments, "fallback": fallback_assignments}),
        metrics_path: json_bytes(summary),
    }
    for path, data in staged_outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return summary


def main() -> None:
    """Run preparation from any working directory using repository defaults."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-dir", type=Path, default=ROOT / "course_materials")
    cli.add_argument("--curated-dir", type=Path, default=ROOT / "data/raw/local/phase2")
    cli.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    cli.add_argument("--audit-dir", type=Path, default=ROOT / "data/private/phase2")
    cli.add_argument("--metrics-path", type=Path, default=ROOT / "reports/metrics/data_preparation.json")
    cli.add_argument("--freeze", action="store_true", help="Create a new frozen split after the input audit.")
    args = cli.parse_args()
    try:
        summary = prepare(args.source_dir, args.curated_dir, args.processed_dir, args.audit_dir,
                          args.metrics_path, freeze=args.freeze)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        cli.exit(1, f"Preparation failed: {error}\n")
    print(f"Prepared {summary['canonical_faqs']} FAQs, {summary['intent_rows']} intent rows "
          f"and {summary['fallback_rows']} fallback evaluation rows.")


if __name__ == "__main__":
    main()
