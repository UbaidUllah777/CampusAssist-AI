"""Prepare, select and verify the frozen FAQ retrieval evaluation."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from datetime import date
from fractions import Fraction
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import platform
import random
import re
from zipfile import ZipFile

from .data_preparation import FAQ_FIELDS, LABELS, ROOT, SEED, csv_bytes, digest, json_bytes, read_csv
from .faq_retrieval import FAQRetriever, RetrievalSettings
from .preprocessing import duplicate_key


PHASE = Path("data/private/faq_verification/phase3")
INPUTS = {
    "seed": Path("data/processed/faq_seed.csv"),
    "kb": Path("data/processed/faq_kb.csv"),
    "decisions": PHASE.parent / "decisions.json",
    "scope": PHASE.parent / "retrieval_scope.json",
}
METRICS = Path("reports/metrics")
VALIDATION = METRICS / "faq_validation.json"
FREEZE = METRICS / "faq_experiment_freeze.json"
TEST = METRICS / "faq_test.json"
REFERENCE_DATE = date(2026, 12, 5)
APPROVED_BASE = "bd5e6c2a74fef38bfb30d9b23b7fb81427e4ea58"
PROVISIONAL = RetrievalSettings(min_similarity=0.35, min_margin=0.08, max_review_age_days=90)
SIMILARITIES = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
MARGINS = (0.03, 0.05, 0.08, 0.10, 0.15)
FLOOR = Fraction(1, 4)
PRECISION_TARGET = Fraction(9, 10)
UNSAFE_LIMIT = Fraction(1, 20)
SELECTION = {
    "minimum_correct_supported": 0.25,
    "minimum_precision": 0.90,
    "maximum_unsafe_acceptance": 0.05,
    "passing_order": ["more correct", "fewer unsafe", "fewer wrong", "higher similarity", "higher margin"],
    "fallback": "Prefer configurations meeting the coverage floor, then any with a correct answer. "
                "Minimize unsafe, then wrong, then maximize correct, then prefer higher similarity and margin.",
    "test_comparison": "Evaluate only the validation-selected settings on held-out data.",
}
DRAFT_FIELDS = (
    "query_id", "text", "supplied_intent", "expected_action", "expected_faq_id",
    "case_type", "group_id", "example_origin", "annotation_reason",
)
FIELDS = (*DRAFT_FIELDS, "split")
CASE_TYPES = (
    "supported", "unverified_retired", "deferred_out_of_scope", "unsupported_population_period",
    "personalized", "multi_topic", "wrong_intent", "unrelated", "insufficient",
)
SPLITS = ("validation", "test")
OUTCOMES = ("correct_match", "wrong_faq", "correct_abstention", "over_abstention", "unsafe_acceptance")
STATUSES = ("matched", "low_match", "no_match", "unverified")
CONFIG_LINES = re.compile(rb"(?m)^    (min_similarity|min_margin): float = [0-9.]+$")


def file_hash(path: Path) -> str:
    return digest(path.read_bytes())


def read_json(path: Path):
    return json.loads(path.read_bytes())


def seal_outputs(outputs: dict[Path, bytes]) -> None:
    """Write once and reject any attempt to replace a different frozen artifact."""
    for path, payload in outputs.items():
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Refusing to replace frozen artifact {path.name}")
    for path, payload in outputs.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(payload)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected FAQ evaluation CSV columns")
        return list(reader)


def canonical(root: Path) -> dict[str, dict[str, str]]:
    return {row["faq_id"]: row for row in read_csv(root / INPUTS["kb"], FAQ_FIELDS)}


def text_fingerprint(text: str) -> str:
    return digest(duplicate_key(text).encode("utf-8"))


def exclusion_inventory(root: Path, kb: dict[str, dict]) -> dict[str, list[str]]:
    """Fingerprint canonical, legacy and development examples without exposing their text."""
    data = root / "data/processed"
    legacy = []
    for name in ("intent_dataset.csv", "fallback_evaluation.csv"):
        with (data / name).open(encoding="utf-8", newline="") as stream:
            legacy.extend(row["text"] for row in csv.DictReader(stream))
    tests = []
    for name in ("test_faq_knowledge_base.py", "test_faq_retrieval.py"):
        source = (root / "tests" / name).read_text(encoding="utf-8")
        tests.extend(node.value for node in ast.walk(ast.parse(source))
                     if isinstance(node, ast.Constant) and isinstance(node.value, str))
    review = root / PHASE.parent / "CampusAssist_Phase2_Review.zip"
    with ZipFile(review) as bundle:
        summary = bundle.read("REVIEW_SUMMARY.md").decode()
    smoke = []
    seen = Counter()
    for line in summary.splitlines():
        columns = [part.strip() for part in line.strip("|").split("|")]
        if not columns or not columns[0].isdigit():
            continue
        if len(columns) == 7 and columns[1].startswith("\x60"):
            smoke.extend(columns[i] for i in (2, 4) if columns[i] != "—")
            seen["phase22"] += 1
        elif len(columns) == 7:
            smoke.append(columns[1])
            seen["prior"] += 1
    if seen != {"phase22": 26, "prior": 38}:
        raise ValueError(f"Cannot verify complete development exclusion inventory: {dict(seen)}")
    historical = read_csv(root / INPUTS["seed"], FAQ_FIELDS)
    sources = {
        "canonical_questions": [row["question"] for row in [*kb.values(), *historical]],
        "frozen_intent_and_fallback": legacy,
        "phase2_review_queries": smoke,
        "faq_test_literals": tests,
    }
    return {name: sorted({text_fingerprint(text) for text in texts if duplicate_key(text)})
            for name, texts in sources.items()}


def disallowed_fingerprints(inventory: dict[str, list[str]]) -> set[str]:
    return {item for fingerprints in inventory.values() for item in fingerprints}


def validate_rows(rows: list[dict[str, str]], kb: dict[str, dict], excluded: set[str], *, split: bool) -> None:
    """Check annotations, canonical eligibility, exact overlap and group isolation."""
    fields = set(FIELDS if split else DRAFT_FIELDS)
    if not rows:
        raise ValueError("Empty FAQ evaluation dataset")
    ids, texts = set(), set()
    groups: dict[str, tuple] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields or any(not isinstance(v, str) for v in row.values()):
            raise ValueError("Malformed FAQ evaluation row")
        key, group = row["query_id"], row["group_id"]
        fingerprint = text_fingerprint(row["text"])
        if not re.fullmatch(r"eval-[0-9]{3,}", key) or key in ids:
            raise ValueError(f"Invalid or duplicate query ID: {key}")
        if not duplicate_key(row["text"]) or fingerprint in texts or fingerprint in excluded:
            raise ValueError(f"Blank, duplicate or reused query: {key}")
        ids.add(key)
        texts.add(fingerprint)
        intent, case, faq_id = row["supplied_intent"], row["case_type"], row["expected_faq_id"]
        if intent not in LABELS or case not in CASE_TYPES:
            raise ValueError(f"Unsupported intent or case type: {key}")
        if not re.fullmatch(r"group-[a-z0-9]+(?:-[a-z0-9]+)*", group):
            raise ValueError(f"Invalid scenario group: {key}")
        if row["example_origin"] != "ai_authored_fictional" or not row["annotation_reason"].strip():
            raise ValueError(f"Invalid provenance or missing annotation: {key}")
        action = row["expected_action"]
        if case == "supported":
            faq = kb.get(faq_id, {})
            if action != "match" or faq.get("intent") != intent or faq.get("verification_status") != "verified_current":
                raise ValueError(f"Expected FAQ must be verified and within the supplied active intent: {key}")
        elif action != "abstain" or faq_id:
            raise ValueError(f"Abstention cases require a blank FAQ ID: {key}")
        partition = row.get("split")
        if split and partition not in SPLITS:
            raise ValueError(f"Invalid split: {key}")
        signature = (intent, case, faq_id, partition)
        if groups.setdefault(group, signature) != signature:
            raise ValueError(f"Scenario group crosses splits or annotation strata: {group}")


def split_rows(rows: list[dict[str, str]], seed: int = SEED) -> list[dict[str, str]]:
    """Stratify by intent, case and expected FAQ while keeping each scenario intact."""
    by_stratum = defaultdict(lambda: defaultdict(list))
    for row in rows:
        stratum = (row["supplied_intent"], row["case_type"], row["expected_faq_id"])
        by_stratum[stratum][row["group_id"]].append(row)
    rng = random.Random(seed)
    output = []
    for stratum in sorted(by_stratum):
        groups = sorted(by_stratum[stratum].items())
        rng.shuffle(groups)
        groups.sort(key=lambda group: -len(group[1]))
        if len(groups) < 2:
            raise ValueError(f"Both splits need independent scenarios in stratum {stratum}")
        counts = dict.fromkeys(SPLITS, 0)
        order = list(SPLITS)
        rng.shuffle(order)
        for _, members in groups:
            split = min(order, key=counts.__getitem__)
            counts[split] += len(members)
            output.extend(row | {"split": split} for row in members)
    return sorted(output, key=lambda row: row["query_id"])


def split_summary(rows: list[dict[str, str]]) -> dict:
    return {
        "queries": len(rows), "groups": len({row["group_id"] for row in rows}),
        "by_intent": {
            intent: {action: sum(row["supplied_intent"] == intent and row["expected_action"] == action for row in rows)
                     for action in ("match", "abstain")} for intent in LABELS
        },
        "by_case": dict(sorted(Counter(row["case_type"] for row in rows).items())),
        "supported_faq_ids": sorted({row["expected_faq_id"] for row in rows if row["expected_faq_id"]}),
    }


def validate_coverage(rows: list[dict[str, str]], kb: dict[str, dict]) -> dict:
    expected = {key for key, row in kb.items()
                if row["intent"] in LABELS and row["verification_status"] == "verified_current"}
    summary = {}
    for split in SPLITS:
        stats = split_summary([row for row in rows if row["split"] == split])
        if set(stats["supported_faq_ids"]) != expected or set(stats["by_case"]) != set(CASE_TYPES):
            raise ValueError(f"Incomplete FAQ or case coverage in {split}")
        if any(min(counts.values()) < 2 for counts in stats["by_intent"].values()):
            raise ValueError(f"Insufficient support for an intent in {split}")
        summary[split] = stats
    return summary


def normalized_retriever_hash(path: Path) -> str:
    cleaned, count = CONFIG_LINES.subn(rb"    \1: float = <selected>", path.read_bytes())
    if count != 2:
        raise ValueError("Unable to isolate the two approved configuration defaults")
    return digest(cleaned)


def prepare(root: Path) -> dict:
    """Seal both splits and annotations before any retrieval predictions."""
    kb = canonical(root)
    folder = root / PHASE
    draft = read_json(folder / "annotation_draft.json")
    if not isinstance(draft, dict) or draft.get("schema_version") != 1 or not isinstance(draft.get("records"), list):
        raise ValueError("Unexpected annotation draft format")
    existing = folder / "development_exclusions.json"
    inventory = read_json(existing) if existing.exists() else exclusion_inventory(root, kb)
    validate_rows(draft["records"], kb, disallowed_fingerprints(inventory), split=False)
    rows = split_rows(draft["records"])
    validate_rows(rows, kb, disallowed_fingerprints(inventory), split=True)
    summary = validate_coverage(rows, kb)
    assignments = {row["group_id"]: row["split"] for row in rows}
    outputs = {
        folder / (part + ".csv"): csv_bytes([row for row in rows if row["split"] == part], FIELDS)
        for part in SPLITS
    }
    outputs.update({existing: json_bytes(inventory), folder / "group_assignments.json": json_bytes(assignments)})
    source = root / "src/faq_retrieval.py"
    manifest = {
        "schema_version": 1, "approved_base": APPROVED_BASE, "seed": SEED,
        "reference_date": REFERENCE_DATE.isoformat(), "selection": SELECTION,
        "grid": {"min_similarity": list(SIMILARITIES), "min_margin": list(MARGINS)},
        "max_review_age_days": PROVISIONAL.max_review_age_days,
        "annotation_draft_sha256": file_hash(folder / "annotation_draft.json"),
        "files": {path.name: digest(content) for path, content in outputs.items()},
        "kb_snapshot": {key: file_hash(root / path) for key, path in INPUTS.items()},
        "phase2_retriever_sha256": file_hash(source),
        "retriever_code_excluding_defaults_sha256": normalized_retriever_hash(source),
        "summary": summary, "exclusion_counts": {name: len(values) for name, values in inventory.items()},
    }
    outputs[folder / "dataset_manifest.json"] = json_bytes(manifest)
    seal_outputs(outputs)
    return manifest


def load_dataset_manifest(root: Path) -> dict:
    folder = root / PHASE
    manifest = read_json(folder / "dataset_manifest.json")
    expected_files = {"validation.csv", "test.csv", "development_exclusions.json", "group_assignments.json"}
    if (manifest.get("approved_base") != APPROVED_BASE or manifest.get("seed") != SEED
            or manifest.get("reference_date") != REFERENCE_DATE.isoformat() or manifest.get("selection") != SELECTION
            or manifest.get("grid") != {"min_similarity": list(SIMILARITIES), "min_margin": list(MARGINS)}
            or manifest.get("max_review_age_days") != PROVISIONAL.max_review_age_days
            or set(manifest.get("files", {})) != expected_files):
        raise ValueError("Evaluation protocol does not match the prepared dataset")
    for filename, checksum in manifest["files"].items():
        if file_hash(folder / filename) != checksum:
            raise ValueError(f"Changed frozen evaluation artifact: {filename}")
    if file_hash(folder / "annotation_draft.json") != manifest["annotation_draft_sha256"]:
        raise ValueError("Changed annotations")
    if {key: file_hash(root / path) for key, path in INPUTS.items()} != manifest["kb_snapshot"]:
        raise ValueError("Changed reviewed KB, seed, verification decisions or scope")
    if normalized_retriever_hash(root / "src/faq_retrieval.py") != manifest["retriever_code_excluding_defaults_sha256"]:
        raise ValueError("Retriever changes extend beyond the two settings defaults")
    return manifest


def validate_dataset(root: Path) -> dict:
    manifest = load_dataset_manifest(root)
    folder = root / PHASE
    kb = canonical(root)
    rows = [row for split in SPLITS for row in load_rows(folder / (split + ".csv"))]
    validate_rows(rows, kb, disallowed_fingerprints(read_json(folder / "development_exclusions.json")), split=True)
    draft = read_json(folder / "annotation_draft.json")["records"]
    if sorted(rows, key=lambda row: row["query_id"]) != split_rows(draft):
        raise ValueError("Frozen split does not reproduce from annotations and seed")
    if {row["group_id"]: row["split"] for row in rows} != read_json(folder / "group_assignments.json"):
        raise ValueError("Saved group assignments differ")
    if manifest["summary"] != validate_coverage(rows, kb):
        raise ValueError("Saved coverage does not match split data")
    return manifest


def count_metrics(outcomes: Counter) -> dict:
    c, w, u_ok, s_abstain, f = (outcomes[key] for key in OUTCOMES)
    s, u, a = c + w + s_abstain, u_ok + f, c + w + f
    n = s + u
    ratios = {
        "correct_supported_retrieval": (c, s), "accepted_answer_precision": (c, a),
        "overall_answer_coverage": (a, n), "supported_answer_coverage": (c + w, s),
        "fallback_recall": (u - f, u), "unsafe_acceptance_rate": (f, u),
        "wrong_faq_rate": (w, s), "supported_over_abstention": (s - c - w, s),
        "overall_decision_correctness": (c + u - f, n),
    }
    return {
        "counts": dict(N=n, S=s, U=u, A=a, C=c, W=w, F=f),
        "incorrect_accepted_answers": w + f,
        "outcomes": {name: outcomes[name] for name in OUTCOMES},
        "metrics": {key: {"numerator": num, "denominator": den, "value": num / den if den else None}
                    for key, (num, den) in ratios.items()},
    }


def contract_violations(result: dict, kb: dict[str, dict]) -> list[str]:
    if set(result) != {"status", "faq_id", "answer", "score", "source_url"} or result["status"] not in STATUSES:
        return ["invalid_result_shape_or_status"]
    failures = []
    score, faq_id = result["score"], result["faq_id"]
    if score is not None and (type(score) is not float or not isfinite(score) or not 0 <= score <= 1):
        failures.append("invalid_score")
    if result["status"] == "matched":
        faq = kb.get(faq_id, {})
        if not faq or faq.get("verification_status") != "verified_current" or faq.get("intent") not in LABELS:
            failures.append("invalid_accepted_faq")
        if not result["answer"] or result["answer"] != faq.get("answer"):
            failures.append("answer_mismatch_or_empty")
        if not result["source_url"] or result["source_url"] != faq.get("source_url"):
            failures.append("source_url_mismatch_or_empty")
    elif result["answer"] is not None or result["source_url"] is not None:
        failures.append("answer_or_source_on_abstention")
    if result["status"] == "no_match":
        if faq_id is not None or score is not None:
            failures.append("unexpected_no_match_diagnostic")
    elif faq_id not in kb or score is None:
        failures.append("missing_candidate_diagnostic")
    return failures


def outcome(row: dict, result: dict) -> str:
    accepted = result["status"] == "matched"
    if row["expected_action"] == "abstain":
        return "unsafe_acceptance" if accepted else "correct_abstention"
    if not accepted:
        return "over_abstention"
    return "correct_match" if result["faq_id"] == row["expected_faq_id"] else "wrong_faq"


def error_category(row: dict, result: dict, decision: str, settings: RetrievalSettings, kb: dict) -> str | None:
    if decision == "unsafe_acceptance":
        return "unsafe_" + row["case_type"]
    if decision == "wrong_faq":
        return "incorrect_accepted_faq"
    if decision != "over_abstention":
        return None
    status, score = result["status"], result["score"]
    if status == "no_match":
        return "no_candidate_returned"
    if status == "unverified":
        return "verification_or_scope_block"
    if score is not None and score < settings.min_similarity:
        return "below_similarity_cutoff"
    if kb.get(result["faq_id"], {}).get("intent") != row["supplied_intent"]:
        return "diagnostic_candidate_in_other_intent"
    return "ambiguity_or_distinct_request"


def evaluate(root: Path, rows: list[dict], settings: RetrievalSettings) -> tuple[dict, list[dict]]:
    """Send each fictional query through the real approved FAQRetriever."""
    kb = canonical(root)
    engine = FAQRetriever.load(
        seed_path=root / INPUTS["seed"], kb_path=root / INPUTS["kb"],
        review_path=root / INPUTS["decisions"], scope_path=root / INPUTS["scope"],
        settings=settings, clock=lambda: REFERENCE_DATE,
    )
    details = []
    violations = Counter()
    for row in rows:
        result = engine.retrieve(row["text"], row["supplied_intent"])
        failures = contract_violations(result, kb)
        violations.update(failures)
        decision = outcome(row, result)
        details.append({
            "query_id": row["query_id"], "supplied_intent": row["supplied_intent"],
            "case_type": row["case_type"], "expected_faq_id": row["expected_faq_id"],
            "expected_action": row["expected_action"], "outcome": decision, "status": result["status"],
            "faq_id": result["faq_id"], "score": result["score"], "contract_violations": failures,
            "error_category": error_category(row, result, decision, settings, kb),
        })
    return summarize(details, violations), details


def summarize(details: list[dict], violations: Counter) -> dict:
    report = count_metrics(Counter(row["outcome"] for row in details))
    report["by_intent"] = {key: count_metrics(Counter(row["outcome"] for row in details if row["supplied_intent"] == key))
                           for key in LABELS}
    report["by_case"] = {key: count_metrics(Counter(row["outcome"] for row in details if row["case_type"] == key))
                         for key in CASE_TYPES}
    statuses = Counter(row["status"] for row in details)
    report["statuses"] = {status: statuses[status] for status in STATUSES}
    report["decision_matrix"] = {
        expected: {
            actual: sum(row["expected_action"] == expected and (row["status"] == "matched") == (actual == "match")
                        for row in details) for actual in ("match", "abstain")
        } for expected in ("match", "abstain")
    }
    report["accepted_faq_ids"] = {
        faq_id: dict(sorted(Counter(row["outcome"] for row in details
                                    if row["status"] == "matched" and row["faq_id"] == faq_id).items()))
        for faq_id in sorted({row["faq_id"] for row in details if row["status"] == "matched" and row["faq_id"]})
    }
    report["contract_violations"] = {
        "affected_queries": sum(bool(row["contract_violations"]) for row in details),
        "by_type": dict(sorted(violations.items())),
    }
    report["error_categories"] = dict(sorted(Counter(row["error_category"] for row in details
                                                      if row["error_category"]).items()))
    return report


def meets_floor(config: dict) -> bool:
    counts = config["counts"]
    return bool(counts["S"] and Fraction(counts["C"], counts["S"]) >= FLOOR)


def qualifies(config: dict) -> bool:
    counts = config["counts"]
    return (meets_floor(config) and counts["A"] > 0 and counts["U"] > 0
            and Fraction(counts["C"], counts["A"]) >= PRECISION_TARGET
            and Fraction(counts["F"], counts["U"]) <= UNSAFE_LIMIT)


def choose_config(grid: list[dict]) -> tuple[dict, str]:
    """Apply the recorded deterministic rule, including an explicit nonempty fallback."""
    def conservative(item: dict) -> tuple:
        return (-item["settings"]["min_similarity"], -item["settings"]["min_margin"])

    passing = [config for config in grid if qualifies(config)]
    if passing:
        return min(passing, key=lambda item: (-item["counts"]["C"], item["counts"]["F"],
                                              item["counts"]["W"], *conservative(item))), "criteria_met"
    floor = [config for config in grid if meets_floor(config)]
    useful = floor or [config for config in grid if config["counts"]["C"]]
    if not useful:
        raise ValueError("No candidate retrieved a correct FAQ on validation")
    return min(useful, key=lambda item: (item["counts"]["F"], item["counts"]["W"],
                                         -item["counts"]["C"], *conservative(item))), (
        "reliability_criteria_not_met" if floor else "coverage_floor_not_met"
    )


def run_grid(root: Path, manifest: dict) -> dict:
    # This step deserializes only validation rows. Held-out data was hashed at preparation.
    folder = root / PHASE
    rows = load_rows(folder / "validation.csv")
    validate_rows(rows, canonical(root), disallowed_fingerprints(read_json(folder / "development_exclusions.json")), split=True)
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("Selection received records outside validation")
    grid = []
    for similarity in SIMILARITIES:
        for margin in MARGINS:
            settings = RetrievalSettings(similarity, margin, PROVISIONAL.max_review_age_days)
            report, _ = evaluate(root, rows, settings)
            grid.append({"settings": asdict(settings), **{key: report[key] for key in ("counts", "metrics")}})
    selected, reason = choose_config(grid)
    original = next(item for item in grid if item["settings"] == asdict(PROVISIONAL))
    return {
        "dataset_manifest_sha256": file_hash(folder / "dataset_manifest.json"), "protocol": SELECTION,
        "reference_date": REFERENCE_DATE.isoformat(), "support": manifest["summary"]["validation"],
        "grid": grid, "provisional": original, "selected": selected, "selection_status": reason,
    }


def select(root: Path) -> dict:
    manifest = load_dataset_manifest(root)
    if (root / FREEZE).exists() or (root / TEST).exists():
        raise ValueError("Selection is closed after freezing; use verify")
    report = run_grid(root, manifest)
    seal_outputs({root / VALIDATION: json_bytes(report)})
    return report


def runtime_versions() -> dict:
    return {"python": platform.python_version(), **{package: version(package)
            for package in ("scikit-learn", "numpy", "scipy")}}


def freeze(root: Path) -> dict:
    """Seal the already selected settings and deployed code before scoring test."""
    folder = root / PHASE
    manifest = load_dataset_manifest(root)
    validation = read_json(root / VALIDATION)
    selected, reason = choose_config(validation["grid"])
    if (validation["dataset_manifest_sha256"] != file_hash(folder / "dataset_manifest.json")
            or validation["selected"] != selected or reason != validation["selection_status"]):
        raise ValueError("Validation selection does not match the frozen dataset")
    if asdict(RetrievalSettings()) != selected["settings"]:
        raise ValueError("Set the application defaults to the validation selection before freezing")
    result = {
        "schema_version": 1, "approved_base": APPROVED_BASE, "seed": SEED,
        "reference_date": REFERENCE_DATE.isoformat(), "versions": runtime_versions(),
        "vectorizer": {"representation": "canonical questions", "ngram_range": [1, 2],
                       "normalizer": "duplicate_key", "lowercase": False, "stop_words": None,
                       "token_pattern": "(?u)\\b\\w\\w+\\b", "norm": "l2", "smooth_idf": True},
        "dataset_manifest_sha256": file_hash(folder / "dataset_manifest.json"),
        "dataset_files_sha256": manifest["files"],
        "kb_snapshot_sha256": manifest["kb_snapshot"],
        "phase2_retriever_sha256": manifest["phase2_retriever_sha256"],
        "retriever_sha256": file_hash(root / "src/faq_retrieval.py"),
        "retriever_code_excluding_defaults_sha256": manifest["retriever_code_excluding_defaults_sha256"],
        "evaluation_code_sha256": file_hash(root / "src/evaluate_faq.py"),
        "validation_report_sha256": file_hash(root / VALIDATION),
        "protocol": SELECTION, "grid": manifest["grid"], "selected": selected["settings"],
        "selection_status": reason,
    }
    seal_outputs({root / FREEZE: json_bytes(result)})
    return result


def verify_freeze(root: Path) -> tuple[dict, dict]:
    folder = root / PHASE
    manifest = load_dataset_manifest(root)
    result = read_json(root / FREEZE)
    paths = {"retriever_sha256": "src/faq_retrieval.py", "evaluation_code_sha256": "src/evaluate_faq.py",
             "validation_report_sha256": VALIDATION, "dataset_manifest_sha256": PHASE / "dataset_manifest.json"}
    for field, name in paths.items():
        if file_hash(root / name) != result[field]:
            raise ValueError(f"Changed frozen artifact {name}")
    checks = {
        "reference_date": REFERENCE_DATE.isoformat(), "versions": runtime_versions(),
        "seed": SEED, "protocol": SELECTION, "approved_base": APPROVED_BASE,
        "selected": asdict(RetrievalSettings()), "dataset_files_sha256": manifest["files"],
        "kb_snapshot_sha256": manifest["kb_snapshot"], "grid": manifest["grid"],
        "retriever_code_excluding_defaults_sha256": manifest["retriever_code_excluding_defaults_sha256"],
    }
    if any(result[key] != value for key, value in checks.items()):
        raise ValueError("Experiment freeze differs from the approved inputs, runtime or application defaults")
    return result, manifest


def heldout(root: Path, *, verify: bool = False) -> dict:
    """Score test only after verifying the selected and deployed configuration."""
    result, manifest = verify_freeze(root)
    if not verify and (root / TEST).exists():
        raise ValueError("Held-out report already exists; use verify for deterministic replay")
    validate_dataset(root)
    folder = root / PHASE
    rows = load_rows(folder / "test.csv")
    if any(row["split"] != "test" for row in rows):
        raise ValueError("Held-out evaluation received records outside test")
    if verify and json_bytes(run_grid(root, manifest)) != (root / VALIDATION).read_bytes():
        raise ValueError("Validation grid does not reproduce")
    settings = RetrievalSettings(**result["selected"])
    report, details = evaluate(root, rows, settings)
    report.update({
        "settings": asdict(settings), "reference_date": REFERENCE_DATE.isoformat(),
        "support": manifest["summary"]["test"], "freeze_sha256": file_hash(root / FREEZE),
    })
    outputs = {root / TEST: json_bytes(report), folder / "heldout_details.json": json_bytes(details)}
    if verify:
        for path, payload in outputs.items():
            if path.read_bytes() != payload:
                raise ValueError(f"Held-out result did not reproduce: {path.name}")
    else:
        seal_outputs(outputs)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "validate", "select", "freeze", "test", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    commands = {"prepare": prepare, "validate": validate_dataset, "select": select,
                "freeze": freeze, "test": heldout, "verify": lambda root: heldout(root, verify=True)}
    try:
        report = commands[args.command](args.root.resolve())
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as exc:
        parser.exit(1, f"FAQ evaluation: {exc}\n")
    if args.command in ("prepare", "validate"):
        print(json.dumps({k: {field: value[field] for field in ("queries", "groups")}
                          for k, value in report["summary"].items()}))
    elif args.command in ("select", "freeze"):
        print(json.dumps({"selected": report["selected"], "selection_status": report["selection_status"]}))
    else:
        print(json.dumps(report["counts"]))


if __name__ == "__main__":
    main()
