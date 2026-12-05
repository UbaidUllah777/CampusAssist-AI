"""Build the private reviewed FAQ dataset from local source decisions."""

import argparse
from collections import Counter
import csv
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlsplit

from .data_preparation import (
    DEFERRED_FAQ_LABEL, FAQ_FIELDS, LABELS, ROOT, Row,
    csv_bytes, json_bytes, validate_faqs, validate_rows,
)
from .preprocessing import duplicate_key


PROCESSED = ROOT / "data" / "processed"
REVIEW = ROOT / "data" / "private" / "faq_verification" / "decisions.json"
METRICS = ROOT / "reports" / "metrics" / "faq_verification.json"
CANONICAL_IDS = tuple(f"faq-{number:03}" for number in range(1, 25))
HISTORICAL_PAGES = {"RO_FAQ_Winter_2024.pdf": 6, "Student_Fees_FAQ_Winter_2024.pdf": 1}
STATUSES = ("historical_unverified", "verified_current", "conflicting", "retired")
VERIFIED = "verified_current"
OFFICIAL_HOSTS = frozenset({
    "www.conestogac.on.ca", "it.conestogac.on.ca", "orientation.conestogac.on.ca",
    "www-assets.conestogac.on.ca", "www.ontario.ca", "osap.gov.on.ca",
})
SCOPES = frozenset({"general", "conditional", "deferred", "unsupported"})


def read_seed(path: Path) -> list[Row]:
    """Read the frozen nine-column historical CSV and validate its taxonomy."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(FAQ_FIELDS):
            raise ValueError("Unexpected FAQ seed CSV headers")
        rows = list(reader)
    validate_faqs(rows, HISTORICAL_PAGES)
    check_ids({row["faq_id"] for row in rows}, "FAQ seed")
    deferred = {row["faq_id"] for row in rows if row["intent"] == DEFERRED_FAQ_LABEL}
    if deferred != {"faq-012"}:
        raise ValueError("FAQ seed must retain faq-012 as the only deferred topic")
    return rows


def check_ids(found: set[str], label: str) -> None:
    """Reject incomplete or expanded canonical coverage."""
    expected = set(CANONICAL_IDS)
    if found != expected:
        raise ValueError(f"{label} has missing IDs {sorted(expected - found)} and extra IDs {sorted(found - expected)}")


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Decode JSON objects without accepting overwritten keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate review JSON key: {key}")
        result[key] = value
    return result


def read_decisions(path: Path) -> dict[str, dict[str, Any]]:
    """Load one versioned verification decision per canonical FAQ."""
    document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("Review JSON must have schema_version 1")
    records = document.get("records")
    if not isinstance(records, dict):
        raise ValueError("Review JSON must contain a records object keyed by FAQ ID")
    check_ids(set(records), "Review")
    return records


def require_text(entry: dict, field: str) -> str:
    """Require a nonempty string in a review object."""
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty {field}")
    return value.strip()


def checked_date(entry: dict, today: date) -> str:
    """Validate a canonical ISO calendar date in the past or present."""
    value = require_text(entry, "checked_on")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid checked_on date, expected YYYY-MM-DD") from exc
    if entry["checked_on"] != parsed.isoformat() or parsed > today:
        raise ValueError("Invalid or future checked_on date, expected YYYY-MM-DD")
    return value


def official_url(value: str) -> bool:
    """Accept only HTTPS URLs with exact approved public authority hostnames."""
    if any(char.isspace() or ord(char) < 32 or char == "\\" for char in value):
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme == "https"
            and url.hostname in OFFICIAL_HOSTS
            and url.netloc.lower() == url.hostname
            and bool(url.path)
        )
    except ValueError:
        return False


def validate_sources(value: Any) -> list[dict]:
    """Require traceable official source entries with paraphrased evidence."""
    if not isinstance(value, list):
        raise ValueError("Missing sources list")
    for source in value:
        if not isinstance(source, dict):
            raise ValueError("Invalid source evidence record")
        for field in ("title", "section", "evidence"):
            require_text(source, field)
        url = require_text(source, "url")
        if source["url"] != url or not official_url(url):
            raise ValueError("Expected an official HTTPS source URL")
        if "effective_context" not in source:
            raise ValueError("Missing effective_context, use null when unpublished")
        if source["effective_context"] is not None:
            require_text(source, "effective_context")
        page = source.get("page")
        if urlsplit(url).path.lower().endswith(".pdf") and page is None:
            raise ValueError("A PDF source requires a page number")
        if page is not None and (type(page) is not int or page < 1):
            raise ValueError("Invalid evidence page number")
    return value


def validate_history(seed: Row, review: dict) -> None:
    """Match decision provenance to the seed and retain historical citations."""
    if review.get("original_status") != seed["verification_status"]:
        raise ValueError("Review original_status differs from the seed")
    references = review.get("historical_references")
    if not isinstance(references, list):
        raise ValueError("Missing historical_references")
    pages = set()
    for ref in references:
        if not isinstance(ref, dict):
            raise ValueError("Invalid historical reference")
        document, page = ref.get("document"), ref.get("page")
        if not isinstance(document, str) or type(page) is not int or not 1 <= page <= HISTORICAL_PAGES.get(document, 0):
            raise ValueError("Invalid historical document or page")
        pages.add((document, page))
    if (seed["source_document"], int(seed["source_page"])) not in pages:
        raise ValueError("The original FAQ source and page must be cited")
    if seed["verification_status"] == "conflicting" and len({document for document, _ in pages}) < 2:
        raise ValueError("A historical conflict requires citations to both documents")


def reviewed_row(seed: Row, review: Any, today: date) -> Row:
    """Validate one manual decision and preserve the seed ID and intent."""
    if not isinstance(review, dict):
        raise ValueError("Invalid review record")
    validate_history(seed, review)
    if "intent" in review and review["intent"] != seed["intent"]:
        raise ValueError("A review cannot change the seed intent")
    status = require_text(review, "status")
    if review["status"] != status or status not in STATUSES:
        raise ValueError("Invalid verification status")
    checked = checked_date(review, today)
    for field in ("topic", "eligibility", "scope", "limitations", "differences", "justification", "redistribution"):
        require_text(review, field)
    scope_type = require_text(review, "scope_type")
    if review["scope_type"] != scope_type or scope_type not in SCOPES or (
        (scope_type == "deferred") != (seed["intent"] == DEFERRED_FAQ_LABEL)
    ):
        raise ValueError("Invalid scope or deferred-topic boundary")
    if type(review.get("policy_changed")) is not bool:
        raise ValueError("Missing boolean policy_changed decision")
    conflict = require_text(review, "conflict_resolution")
    if review["conflict_resolution"] != conflict or conflict not in {"none", "resolved", "unresolved"} or (
        (status == "conflicting") != (conflict == "unresolved")
    ):
        raise ValueError("Inconsistent or unresolved conflict decision")
    if seed["verification_status"] == "conflicting" and conflict == "none":
        raise ValueError("Historical conflict requires an explicit resolution")
    sources = validate_sources(review.get("sources"))
    if status in {VERIFIED, "retired"} and not sources:
        raise ValueError("Verified or retired decisions require official provenance")
    if conflict == "resolved" and (status != VERIFIED or len({source["url"] for source in sources}) < 2):
        raise ValueError("A resolved conflict requires a verified decision and two official sources")
    if status == VERIFIED and scope_type == "unsupported":
        raise ValueError("A verified FAQ needs a supported scope")

    question = require_text(review, "question")
    if not duplicate_key(question):
        raise ValueError("Reviewed question must contain alphanumeric content")
    row = seed | {
        "question": question,
        "answer": require_text(review, "answer"),
        "verification_status": status,
    }
    if status == VERIFIED:
        primary = sources[0]
        row.update(source_document=primary["title"], source_page=str(primary.get("page") or ""),
                   source_url=primary["url"], verified_on=checked)
    return row


def aggregate(rows: list[Row], reviews: dict[str, dict]) -> dict:
    """Report verification coverage without exporting questions or private evidence."""
    statuses = Counter(row["verification_status"] for row in rows)
    by_intent = {}
    for intent in (*LABELS, DEFERRED_FAQ_LABEL):
        counts = Counter(row["verification_status"] for row in rows if row["intent"] == intent)
        by_intent[intent] = {status: counts[status] for status in STATUSES}
    verified = statuses[VERIFIED]
    deferred = by_intent[DEFERRED_FAQ_LABEL]
    active_verified = {intent: by_intent[intent][VERIFIED] for intent in LABELS}
    dates = sorted(review["checked_on"].strip() for review in reviews.values())
    return {
        "historical_faq_count": len(rows),
        "reviewed_count": len(reviews),
        "status_counts": {status: statuses[status] for status in STATUSES},
        "percent_verified": round(100 * verified / len(rows), 2),
        "verification_status_by_intent": by_intent,
        "conflicts_resolved": sum(review["conflict_resolution"] == "resolved" for review in reviews.values()),
        "conflicts_unresolved": statuses["conflicting"],
        "retired_count": statuses["retired"],
        "active_intent_coverage": {
            "total_intents": len(LABELS),
            "intents_with_verified_faq": sum(count > 0 for count in active_verified.values()),
            "verified_faq_count": sum(active_verified.values()),
            "verified_faq_by_intent": active_verified,
        },
        "deferred_topic_coverage": {
            "intent": DEFERRED_FAQ_LABEL,
            "reviewed": sum(deferred.values()),
            "verified": deferred[VERIFIED],
            "included_in_active_intents": False,
        },
        "changed_policy_answers": sum(
            row["verification_status"] == VERIFIED and reviews[row["faq_id"]]["policy_changed"]
            for row in rows
        ),
        "date_checked": {"first": dates[0], "last": dates[-1]},
        "distinct_official_source_urls": len({
            source["url"] for review in reviews.values() for source in review["sources"]
        }),
        "coverage_gaps": {
            "nonverified_faq_ids": [row["faq_id"] for row in rows if row["verification_status"] != VERIFIED],
            "active_intents_without_verification": [intent for intent in LABELS if not active_verified[intent]],
            "limitations": [
                "Verification is scoped to the audience and terms recorded for each decision.",
                "Account details and individualized eligibility remain outside the knowledge base.",
                "Counts measure reviewed source coverage; retrieval has not been evaluated.",
            ],
        },
    }


def build(seed_path: Path, review_path: Path, *, today: date | None = None) -> tuple[list[Row], dict]:
    """Build and validate the complete canonical FAQ set and aggregate counts."""
    seed = {row["faq_id"]: row for row in read_seed(seed_path)}
    reviews = read_decisions(review_path)
    cutoff = today or date.today()
    rows = []
    for faq_id in CANONICAL_IDS:
        try:
            rows.append(reviewed_row(seed[faq_id], reviews[faq_id], cutoff))
        except ValueError as exc:
            raise ValueError(f"{faq_id}: {exc}") from exc
    validate_rows(rows, FAQ_FIELDS, "faq_id")
    if len({duplicate_key(row["question"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate reviewed canonical question")
    return rows, aggregate(rows, reviews)


def write_output(path: Path, payload: bytes) -> None:
    """Write one validated artifact without leaving a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    """Build or compare the two artifacts using only local files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "validate"))
    parser.add_argument("--seed", type=Path, default=PROCESSED / "faq_seed.csv")
    parser.add_argument("--decisions", type=Path, default=REVIEW)
    parser.add_argument("--output", type=Path, default=PROCESSED / "faq_kb.csv")
    parser.add_argument("--metrics", type=Path, default=METRICS)
    args = parser.parse_args()
    if len({path.resolve() for path in (args.seed, args.decisions, args.output, args.metrics)}) != 4:
        parser.error("Inputs and outputs must be distinct paths")
    try:
        rows, metrics = build(args.seed, args.decisions)
        artifacts = ((args.output, csv_bytes(rows, FAQ_FIELDS)), (args.metrics, json_bytes(metrics)))
        for path, payload in artifacts:
            if args.command == "build":
                write_output(path, payload)
            elif path.read_bytes() != payload:
                raise ValueError(f"Artifact differs from validated local inputs: {path}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"FAQ knowledge base: {exc}\n")
    print(f"{args.command}: {len(rows)} FAQs, {metrics['status_counts'][VERIFIED]} verified")


if __name__ == "__main__":
    main()
