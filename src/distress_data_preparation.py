"""Validate, split and freeze the fictional distress dataset."""
import argparse
from collections import Counter, defaultdict
import csv
from difflib import SequenceMatcher
from hashlib import sha256
from io import StringIO
from itertools import combinations, product
import json
from pathlib import Path
import random
import re
from typing import TypedDict

from .preprocessing import duplicate_key

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path("data/private/distress")
DATASET = Path("data/processed/distress_dataset.csv")
GUIDE = Path("documentation/distress_annotation_guide.md")
REPORT = Path("reports/metrics/distress_dataset.json")
SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)
LABELS = (0, 1)
ORIGINS = {"team_authored", "team_paraphrase", "synthetic"}
FIELDS = ("query_id", "text", "distress_label", "example_origin", "group_id", "split")
CONFIG = {
    "version": 1, "seed": 42, "ratios": dict(zip(SPLITS, RATIOS)),
    "minimum_groups_per_label_per_split": 1,
    "word_jaccard": 0.60, "character_similarity": 0.86, "template_prefix_words": 4,
}
REFERENCES = {
    "intent": "data/processed/intent_dataset.csv",
    "fallback": "data/processed/fallback_evaluation.csv",
    "faq_knowledge_base": "data/processed/faq_kb.csv",
    "faq_original_validation": "data/private/faq_verification/phase3/validation.csv",
    "faq_original_test": "data/private/faq_verification/phase3/test.csv",
    "faq_v2_validation": "data/private/faq_verification/phase3b/validation.csv",
    "faq_v2_test": "data/private/faq_verification/phase3b/test.csv",
}


REQUIRED_REFERENCES = ("intent", "fallback")
OPTIONAL_REFERENCES = tuple(name for name in REFERENCES if name not in REQUIRED_REFERENCES)
FREEZE = PRIVATE / "freeze.json"


class Example(TypedDict):
    query_id: str
    text: str
    distress_label: int
    example_origin: str
    group_id: str


class Row(Example):
    split: str


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def read_source(path: Path) -> tuple[list[Example], dict[str, dict]]:
    """Read one explicitly identified fictional scenario per source line."""
    examples: list[Example] = []
    provenance = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split("|")
        if len(fields) < 5 or not all(field.strip() for field in fields):
            raise ValueError(f"Malformed source scenario on line {number}")
        identifier, label, category, rationale, *messages = fields
        if not re.fullmatch(r"[0-9]{2,}", identifier) or label not in {"0", "1"}:
            raise ValueError(f"Invalid scenario ID or label on line {number}")
        group = f"distress-g{int(identifier):03d}"
        if group in provenance:
            raise ValueError(f"Duplicate scenario group {group}")
        provenance[group] = {
            "category": category, "label": int(label), "rationale": rationale,
            "origin": "synthetic", "generation_method": "Codex authored fictional scenario variants individually",
            "review_status": "assistant annotated; independent human review pending",
            "query_ids": [],
        }
        for index, message in enumerate(messages, 1):
            query = f"distress-{int(identifier):03d}-{index:02d}"
            examples.append({"query_id": query, "text": message, "distress_label": int(label),
                             "example_origin": "synthetic", "group_id": group})
            provenance[group]["query_ids"].append(query)
    return examples, provenance


def validate_rows(rows: list, *, assigned: bool = True) -> None:
    """Check schema, IDs, normalized uniqueness, labels, and split coverage."""
    fields = set(FIELDS if assigned else FIELDS[:-1])
    ids = set()
    labels_by_text = {}
    groups = {}
    coverage = defaultdict(set)
    for row in rows:
        if set(row) != fields:
            raise ValueError("Invalid distress schema")
        query, group = row["query_id"], row["group_id"]
        if not isinstance(query, str) or not re.fullmatch(r"distress-[0-9]{3,}-[0-9]{2,}", query):
            raise ValueError("Invalid distress query ID")
        if not isinstance(group, str) or not re.fullmatch(r"distress-g[0-9]{3,}", group):
            raise ValueError(f"Invalid scenario group for {query}")
        if query in ids:
            raise ValueError(f"Duplicate query ID: {query}")
        ids.add(query)
        label = row["distress_label"]
        if type(label) is not int or label not in LABELS:
            raise ValueError(f"Invalid binary label for {query}")
        if not isinstance(row["example_origin"], str) or row["example_origin"] not in ORIGINS:
            raise ValueError(f"Invalid origin for {query}")
        text = row["text"]
        key = duplicate_key(text) if isinstance(text, str) else ""
        if not key:
            raise ValueError(f"Empty or unusable text for {query}")
        if key in labels_by_text:
            issue = "Conflicting labels" if labels_by_text[key] != label else "Normalized duplicate"
            raise ValueError(f"{issue} at {query}")
        labels_by_text[key] = label
        split = row.get("split")
        if assigned and split not in SPLITS:
            raise ValueError(f"Invalid split for {query}")
        if group in groups and groups[group] != (label, split):
            raise ValueError(f"Scenario label conflict or group leakage: {group}")
        groups[group] = (label, split)
        coverage[label, split].add(group)
    needed = product(LABELS, SPLITS if assigned else (None,))
    for pair in needed:
        minimum = CONFIG["minimum_groups_per_label_per_split"] if assigned else len(SPLITS)
        if len(coverage[pair]) < minimum:
            raise ValueError(f"Insufficient independent class support for {pair}")


def assign_splits(examples: list[Example]) -> dict[str, str]:
    """Stratify independent groups by label and balance row load within class quotas."""
    validate_rows(examples, assigned=False)
    counts = {label: Counter() for label in LABELS}
    for row in examples:
        counts[row["distress_label"]][row["group_id"]] += 1
    rng = random.Random(CONFIG["seed"])
    assignments = {}
    for groups in counts.values():
        quotas = [1] * len(SPLITS)
        targets = [len(groups) * ratio for ratio in RATIOS]
        for _ in range(len(groups) - len(SPLITS)):
            index = max(range(len(SPLITS)), key=lambda i: targets[i] - quotas[i])
            quotas[index] += 1
        group_order = sorted(groups)
        rng.shuffle(group_order)
        group_order.sort(key=groups.__getitem__, reverse=True)
        assigned_counts = [0] * len(SPLITS)
        assigned_rows = [0] * len(SPLITS)
        row_targets = [sum(groups.values()) * ratio for ratio in RATIOS]
        for group in group_order:
            available = [i for i in range(len(SPLITS)) if assigned_counts[i] < quotas[i]]
            index = max(available, key=lambda i: row_targets[i] - assigned_rows[i])
            assignments[group] = SPLITS[index]
            assigned_counts[index] += 1
            assigned_rows[index] += groups[group]
    return assignments


def csv_bytes(rows: list[Row]) -> bytes:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def read_dataset(path: Path) -> list[Row]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Invalid distress CSV headers")
        rows = []
        for row in reader:
            if row["distress_label"] not in {"0", "1"}:
                raise ValueError("Invalid binary label in CSV")
            row["distress_label"] = int(row["distress_label"])
            rows.append(row)
    validate_rows(rows)
    return rows


def near_match(left: str, left_words: set[str], right: str, right_words: set[str]) -> bool:
    overlap = len(left_words & right_words) / len(left_words | right_words)
    if overlap >= CONFIG["word_jaccard"]:
        return True
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    cutoff = CONFIG["character_similarity"]
    return matcher.real_quick_ratio() >= cutoff and matcher.quick_ratio() >= cutoff and matcher.ratio() >= cutoff


def index_rows(rows: list[Row]) -> list[tuple[Row, str, set[str]]]:
    indexed = []
    for row in rows:
        key = duplicate_key(row["text"])
        indexed.append((row, key, set(key.split())))
    return indexed


def repeated_openings(rows: list[Row]) -> list[dict]:
    """Collect review evidence for openings shared by different scenarios."""
    prefixes = defaultdict(list)
    size = CONFIG["template_prefix_words"]
    for row in rows:
        words = duplicate_key(row["text"]).split()
        if len(words) >= size:
            prefixes[" ".join(words[:size])].append(
                {"query_id": row["query_id"], "group_id": row["group_id"], "split": row["split"]}
            )
    return [
        {"opening": prefix, "matches": matches}
        for prefix, matches in sorted(prefixes.items())
        if len({item["group_id"] for item in matches}) > 1
    ]


def audit_overlap(rows: list[Row], root: Path, historical: dict | None = None) -> dict:
    """Audit internal pairs and the reference scope selected for this run."""
    indexed = index_rows(rows)
    cross_groups, within_groups, cross_splits = set(), 0, 0
    near_pairs = []
    for (a, left, left_words), (b, right, right_words) in combinations(indexed, 2):
        if near_match(left, left_words, right, right_words):
            if a["group_id"] == b["group_id"]:
                within_groups += 1
            else:
                cross_groups.add(tuple(sorted((a["group_id"], b["group_id"]))))
                cross_splits += a["split"] != b["split"]
                near_pairs.append((a["query_id"], b["query_id"]))
    return {
        "normalized_duplicate_pairs": 0, "within_group_near_pairs": within_groups,
        "cross_group_near_pairs": len(near_pairs), "cross_group_near_group_pairs": len(cross_groups),
        "cross_split_near_pairs": cross_splits, "repeated_opening_count": len(repeated_openings(rows)),
        "references": audit_references(indexed, root, historical=historical),
        "private_near_pairs": near_pairs,
    }


def audit_references(
    indexed: list[tuple[Row, str, set[str]]], root: Path, names=tuple(REFERENCES), *,
    historical: dict | None = None,
) -> dict:
    references = {}
    for name in names:
        prior = historical.get(name) if historical is not None else None
        if prior is not None and prior["status"] != "checked":
            references[name] = prior.copy()
            continue
        path = root / REFERENCES[name]
        if not path.is_file():
            if prior is not None:
                raise ValueError(f"Frozen reference missing: {name}")
            references[name] = {"status": "blocked_missing_reference"}
            continue
        content = path.read_bytes()
        checksum = digest(content)
        if prior is not None and checksum != prior["reference_sha256"]:
            raise ValueError(f"Frozen reference SHA-256 mismatch: {name}")
        field = "question" if name == "faq_knowledge_base" else "text"
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
        if field not in (reader.fieldnames or ()):
            raise ValueError(f"Missing reference text column: {name}")
        keys = [duplicate_key(row[field] or "") for row in reader]
        exact, near = 0, 0
        candidates = []
        for reference_index, right in enumerate(keys, 1):
            if not right:
                continue
            right_words = set(right.split())
            for row, left, left_words in indexed:
                if left == right:
                    exact += 1
                    candidates.append((row["query_id"], reference_index, "exact"))
                elif near_match(left, left_words, right, right_words):
                    near += 1
                    candidates.append((row["query_id"], reference_index, "near"))
        references[name] = {"status": "checked", "rows": len(keys), "reference_sha256": checksum,
                            "exact_pairs": exact, "near_pairs": near,
                            "private_candidates": candidates}
    return references


def statistics(rows: list[Row], provenance: dict, audit: dict) -> dict:
    lengths = sorted(len(row["text"].split()) for row in rows)
    split_counts = {}
    for split in SPLITS:
        part = [row for row in rows if row["split"] == split]
        split_counts[split] = {
            "rows": len(part), "groups": len({row["group_id"] for row in part}),
            "labels": dict(Counter(row["distress_label"] for row in part)),
            "groups_by_label": {label: len({r["group_id"] for r in part if r["distress_label"] == label})
                                for label in LABELS},
            "categories": dict(Counter(provenance[row["group_id"]]["category"] for row in part)),
        }
    public_audit = {k: v for k, v in audit.items() if not k.startswith("private_")}
    public_audit["references"] = {
        name: {k: v for k, v in result.items() if not k.startswith("private_")}
        for name, result in audit["references"].items()
    }
    return {
        "rows": len(rows), "groups": len(provenance), "labels": dict(Counter(r["distress_label"] for r in rows)),
        "origins": dict(Counter(r["example_origin"] for r in rows)), "splits": split_counts,
        "category_groups": dict(Counter(item["category"] for item in provenance.values())),
        "category_groups_by_label": {
            label: dict(Counter(item["category"] for item in provenance.values() if item["label"] == label))
            for label in LABELS
        },
        "words": {"min": lengths[0], "median": (lengths[(len(lengths)-1)//2] + lengths[len(lengths)//2])/2,
                  "max": lengths[-1], "histogram": dict(Counter(lengths)),
                  "histogram_by_label": {
                      label: dict(Counter(len(row["text"].split()) for row in rows if row["distress_label"] == label))
                      for label in LABELS
                  }},
        "audit": public_audit,
    }


def frozen_reference_scope(root: Path, manifest: bytes) -> dict:
    """Recover the original reference scope from the authenticated historical report."""
    try:
        report = (root / REPORT).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("Restore the original frozen aggregate report from the review package") from exc
    if digest(report) != json.loads(manifest)["generated_sha256"][REPORT.as_posix()]:
        raise ValueError("Frozen aggregate report SHA-256 mismatch")
    return json.loads(report)["audit"]["references"]


def rebuild(root: Path = ROOT, *, verify: bool = False) -> dict:
    source = root / PRIVATE / "scenarios.txt"
    examples, provenance = read_source(source)
    assignments = assign_splits(examples)
    rows = [{**row, "split": assignments[row["group_id"]]} for row in examples]
    validate_rows(rows)
    freeze_path = root / FREEZE
    existing = freeze_path.read_bytes() if verify or freeze_path.exists() else None
    if existing is not None:
        scope = frozen_reference_scope(root, existing)
        audit = audit_overlap(rows, root, historical=scope)
    else:
        scope = {name: {"status": "not_run_separate_optional_audit"} for name in OPTIONAL_REFERENCES}
        audit = audit_overlap(rows, root, historical=scope)
        for name in REQUIRED_REFERENCES:
            if audit["references"][name]["status"] != "checked":
                raise ValueError(f"Required reference missing: {name}")
    if audit["cross_group_near_pairs"] or any(
        result.get("exact_pairs", 0) or result.get("near_pairs", 0) for result in audit["references"].values()
    ):
        if not verify and not (source.parent / "freeze.json").exists():
            (source.parent / "lexical_review_pending.json").write_bytes(json_bytes(audit))
        raise ValueError("Unresolved lexical overlap in distress or reference groups")
    stats = statistics(rows, provenance, audit)
    payloads = {
        DATASET: csv_bytes(rows), PRIVATE / "provenance.json": json_bytes(provenance),
        PRIVATE / "split_assignments.json": json_bytes(assignments),
        PRIVATE / "annotation_config.json": json_bytes(CONFIG), REPORT: json_bytes(stats),
    }
    freeze = json_bytes({
        "source_sha256": digest(source.read_bytes()), "annotation_guide_sha256": digest(
            (root / GUIDE).read_text(encoding="utf-8-sig").encode("utf-8")),
        "generated_sha256": {path.as_posix(): digest(data) for path, data in payloads.items()},
    })
    if existing is not None and existing != freeze:
        raise ValueError("Rebuild differs from the frozen dataset or inputs")
    for relative, data in payloads.items():
        path = root / relative
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Frozen output changed: {relative}")
        else:
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Refusing to overwrite a differing output: {relative}")
    if not verify:
        for relative, data in payloads.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.open("xb") as handle:
                    handle.write(data)
        if not freeze_path.exists():
            with freeze_path.open("xb") as handle:
                handle.write(freeze)
    return stats


def audit_optional(root: Path = ROOT) -> tuple[Path, dict]:
    """Write a content-addressed private review of currently available FAQ inputs."""
    rebuild(root, verify=True)
    dataset = root / DATASET
    manifest = (root / FREEZE).read_bytes()
    expected = json.loads(manifest)["generated_sha256"][DATASET.as_posix()]
    rows = read_dataset(dataset)
    if digest(csv_bytes(rows)) != expected:
        raise ValueError("Frozen dataset SHA-256 mismatch")
    references = audit_references(index_rows(rows), root, OPTIONAL_REFERENCES)
    report = {
        "dataset_sha256": expected, "freeze_sha256": digest(manifest),
        "audit_thresholds": {key: CONFIG[key] for key in ("word_jaccard", "character_similarity")},
        "integration_review_blocked": any(
            result.get("exact_pairs", 0) or result.get("near_pairs", 0) for result in references.values()
        ),
        "references": references,
    }
    payload = json_bytes(report)
    path = root / PRIVATE / "optional_audits" / f"{digest(payload)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError("Existing optional audit differs from its content hash") from None
    return path, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "audit-optional"))
    args = parser.parse_args()
    try:
        if args.command == "audit-optional":
            path, report = audit_optional()
            print(f"Optional FAQ audit: {path.relative_to(ROOT)}")
            for name, result in report["references"].items():
                print(f"{name}: {result['status']}, {result.get('exact_pairs', 0)} exact, "
                      f"{result.get('near_pairs', 0)} near")
            if report["integration_review_blocked"]:
                parser.exit(2, "Integration review blocked by optional FAQ overlap candidates.\n")
            return
        stats = rebuild(verify=args.command == "verify")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Distress preparation: {exc}\n")
    print(f"{args.command}: {stats['rows']} messages in {stats['groups']} independent scenario groups")


if __name__ == "__main__":
    main()
