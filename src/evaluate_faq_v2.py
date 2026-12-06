"""Freeze and replay the paired Phase 3B FAQ retrieval experiment."""

import argparse
import ast
import csv
from collections import Counter
from dataclasses import asdict
from difflib import SequenceMatcher
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

from .data_preparation import FAQ_FIELDS, ROOT, SEED, csv_bytes, digest, json_bytes, read_csv
from .evaluate_faq import (
    FIELDS, INPUTS, METRICS, PHASE, REFERENCE_DATE, SELECTION, SPLITS,
    canonical, choose_config, contract_violations, disallowed_fingerprints, error_category,
    file_hash, load_rows, outcome, qualifies, read_json, runtime_versions, seal_outputs,
    split_rows, summarize, text_fingerprint, validate_coverage, validate_rows,
)
from .faq_retrieval import FAQRetriever, RetrievalSettings
from .faq_retrieval_v2 import CROSS_INTENT_LIMIT, FAQRetrieverV2, VARIANTS, V2Configuration
from .preprocessing import duplicate_key


BASE_COMMIT = "3e5dc07dcf06a6c9fcc3940fbe5e92635880ac38"
BASE_SETTINGS = RetrievalSettings(0.30, 0.03, 90)
LOCAL = PHASE.with_name("phase3b")
ALIASES = LOCAL / "aliases.json"
PLAN = LOCAL / "preregistration.json"
DATASET = LOCAL / "dataset_manifest.json"
VALIDATION = METRICS / "faq_v2_validation.json"
FREEZE = METRICS / "faq_v2_experiment_freeze.json"
TEST = METRICS / "faq_v2_test.json"
COMPARISON = METRICS / "faq_v2_comparison.json"
GRID = {"similarity": [0.22, 0.26, 0.30, 0.34], "margin": [0.03, 0.05, 0.08]}
INPUT_PATHS = {
    **INPUTS, "aliases": ALIASES, "baseline_retriever": Path("src/faq_retrieval.py"),
    "baseline_evaluator": Path("src/evaluate_faq.py"),
    "baseline_freeze": METRICS / "faq_experiment_freeze.json",
    "baseline_validation": METRICS / "faq_validation.json",
    "baseline_test": METRICS / "faq_test.json",
    "v2_retriever": Path("src/faq_retrieval_v2.py"), "v2_evaluator": Path("src/evaluate_faq_v2.py"),
}
CORPUS_FILES = (
    "annotation_draft.json", "development_exclusions.json", "group_assignments.json", "validation.csv", "test.csv",
)
CORRECT = {"correct_match", "correct_abstention"}
INCORRECT_ACCEPT = {"wrong_faq", "unsafe_acceptance"}
PROTOCOL = {
    **SELECTION,
    "desirable_correct_supported": 0.50,
    "variant_tie_break": list(VARIANTS),
    "deployment": "Require passing validation and paired held-out targets, more correct answers "
                  "than baseline, no newly introduced incorrect acceptances or contract violations, "
                  "and passing critical safety regressions. Otherwise use guided FAQ demonstration "
                  "with fallback and keep free-text V2 experimental.",
    "cross_intent_limit": CROSS_INTENT_LIMIT,
    "near_duplicate_rule": "Normalized text, token-set Jaccard >= 0.70 and ordered character "
                           "ratio >= 0.88. Reject cross-group and prior-source matches.",
}


def make_plan(root: Path) -> dict:
    return {
        "schema_version": 1, "baseline_commit": BASE_COMMIT, "baseline_settings": asdict(BASE_SETTINGS),
        "variants": list(VARIANTS), "grid": GRID, "protocol": PROTOCOL, "reference_date": REFERENCE_DATE.isoformat(),
        "seed": SEED, "input_sha256": {name: file_hash(root / path) for name, path in INPUT_PATHS.items()},
        "versions": runtime_versions(),
    }


def preregister(root: Path) -> dict:
    if any((root / LOCAL / name).exists() for name in ("annotation_draft.json", "validation.csv", "test.csv")):
        raise ValueError("Preregister the structure before preparing the fresh corpus")
    plan = make_plan(root)
    seal_outputs({root / PLAN: json_bytes(plan)})
    return plan


def check_plan(root: Path) -> dict:
    plan = read_json(root / PLAN)
    if plan != make_plan(root):
        raise ValueError("Changed preregistered code, dataset inputs, environment or protocol")
    return plan


def exclusion_texts(root: Path, kb: dict) -> dict[str, list[str]]:
    """Collect local text for lexical comparison. Only fingerprints are retained in the audit."""
    tests = []
    for path in sorted((root / "tests").glob("test_*.py")):
        tests.extend(
            node.value for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
    with ZipFile(root / PHASE.parent / "CampusAssist_Phase2_Review.zip") as archive:
        summary = archive.read("REVIEW_SUMMARY.md").decode("utf-8")
    development = []
    for line in summary.splitlines():
        cells = [part.strip() for part in line.strip("|").split("|")]
        if len(cells) == 7 and cells[0].isdigit():
            development.extend(cells[i].strip(chr(96)) for i in ((2, 4) if cells[1].startswith(chr(96)) else (1,)))
    legacy = []
    for name in ("intent_dataset.csv", "fallback_evaluation.csv"):
        with (root / "data" / "processed" / name).open(encoding="utf-8", newline="") as stream:
            legacy.extend(row["text"] for row in csv.DictReader(stream, strict=True))
    prior = [row for split in SPLITS for row in load_rows(root / PHASE / (split + ".csv"))]
    return {
        "canonical": [row["question"] for row in [*kb.values(), *read_csv(root / INPUTS["seed"], FAQ_FIELDS)]],
        "aliases": [row["question"] for row in read_json(root / ALIASES)["aliases"]],
        "original_phase3": [row["text"] for row in prior],
        "frozen_intent_fallback": legacy,
        "regression_test_literals": tests,
        "previous_phase2_smoke": development,
    }


def audit_near_duplicates(rows: list[dict], sources: dict[str, list[str]]) -> list[dict]:
    """Compare normalized strings within the fresh corpus and against prior sources."""
    previous = [
        (name, text_fingerprint(text), normal, set(normal.split()))
        for name, texts in sources.items()
        for normal, text in sorted({(duplicate_key(text), text) for text in texts})
        if len(normal.split()) >= 3
    ]
    fresh = [(row, duplicate_key(row["text"]), set(duplicate_key(row["text"]).split())) for row in rows]

    def close(left: str, a: set[str], right: str, b: set[str]) -> bool:
        return bool(a | b) and len(a & b) / len(a | b) >= 0.70 and SequenceMatcher(
            None, left, right, autojunk=False,
        ).ratio() >= 0.88

    flagged = [
        {"query_id": row["query_id"], "source": category, "other": fingerprint}
        for row, text, tokens in fresh
        for category, fingerprint, other_text, other_tokens in previous
        if close(text, tokens, other_text, other_tokens)
    ]
    flagged.extend(
        {"query_id": row["query_id"], "source": "fresh_other_group", "other": other["query_id"]}
        for (row, text, tokens), (other, other_text, other_tokens) in combinations(fresh, 2)
        if row["group_id"] != other["group_id"] and close(text, tokens, other_text, other_tokens)
    )
    return flagged


def prepare(root: Path) -> dict:
    check_plan(root)
    folder = root / LOCAL
    kb = canonical(root)
    draft = read_json(folder / "annotation_draft.json")
    if not isinstance(draft, dict) or draft.get("schema_version") != 1 or not isinstance(draft.get("records"), list):
        raise ValueError("Invalid fictional evaluation annotation draft")
    rows = draft["records"]
    sources = exclusion_texts(root, kb)
    prior_inventory = read_json(root / PHASE / "development_exclusions.json")
    inventory = {
        **prior_inventory,
        **{name: sorted({text_fingerprint(text) for text in texts if duplicate_key(text)})
           for name, texts in sources.items()},
    }
    excluded = disallowed_fingerprints(inventory)
    validate_rows(rows, kb, excluded, split=False)
    flagged = audit_near_duplicates(rows, sources)
    if flagged:
        raise ValueError(f"Near-duplicate review required: {flagged}")
    grouped = split_rows(rows)
    validate_rows(grouped, kb, excluded, split=True)
    assignments = {row["group_id"]: row["split"] for row in grouped}
    outputs = {
        folder / "development_exclusions.json": json_bytes(inventory),
        folder / "group_assignments.json": json_bytes(assignments),
        **{folder / (split + ".csv"): csv_bytes([r for r in grouped if r["split"] == split], FIELDS)
           for split in SPLITS},
    }
    manifest = {
        "preregistration_sha256": file_hash(root / PLAN), "summary": validate_coverage(grouped, kb),
        "files_sha256": {
            "annotation_draft.json": file_hash(folder / "annotation_draft.json"),
            **{path.name: digest(payload) for path, payload in outputs.items()},
        },
        "leakage_audit": {
            "exact_matches": 0, "flagged_cross_group_or_prior_near_matches": 0,
            "exclusion_counts": {name: len(values) for name, values in sorted(inventory.items())},
            "near_duplicate_sources": sorted(sources),
            "prior_phase3_smoke": "Only its label-level output survives. Raw queries were unavailable for comparison.",
        },
    }
    outputs[root / DATASET] = json_bytes(manifest)
    seal_outputs(outputs)
    return manifest


def check_dataset_files(root: Path) -> dict:
    check_plan(root)
    manifest = read_json(root / DATASET)
    if (
        manifest["preregistration_sha256"] != file_hash(root / PLAN)
        or set(manifest["files_sha256"]) != set(CORPUS_FILES)
        or any(file_hash(root / LOCAL / name) != value for name, value in manifest["files_sha256"].items())
    ):
        raise ValueError("Changed frozen corpus or group assignment")
    return manifest


def validation_rows(root: Path) -> list[dict]:
    rows = load_rows(root / LOCAL / "validation.csv")
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("Selection may consume only validation records")
    return rows


def validate_dataset(root: Path) -> dict:
    manifest = check_dataset_files(root)
    folder = root / LOCAL
    kb = canonical(root)
    rows = [row for split in SPLITS for row in load_rows(folder / (split + ".csv"))]
    validate_rows(rows, kb, disallowed_fingerprints(read_json(folder / "development_exclusions.json")), split=True)
    if (
        sorted(rows, key=lambda row: row["query_id"]) != split_rows(read_json(folder / "annotation_draft.json")["records"])
        or {row["group_id"]: row["split"] for row in rows} != read_json(folder / "group_assignments.json")
        or validate_coverage(rows, kb) != manifest["summary"]
    ):
        raise ValueError("Frozen FAQ V2 corpus cannot be reproduced")
    return manifest


def engine_kwargs(root: Path) -> dict:
    return {
        "seed_path": root / INPUTS["seed"], "kb_path": root / INPUTS["kb"],
        "review_path": root / INPUTS["decisions"], "scope_path": root / INPUTS["scope"],
        "clock": lambda: REFERENCE_DATE,
    }


def evaluate(root: Path, rows: list[dict], config: V2Configuration | None) -> tuple[dict, list[dict]]:
    kb = canonical(root)
    settings = config.settings if config is not None else BASE_SETTINGS
    kwargs = engine_kwargs(root)
    engine = (
        FAQRetrieverV2.load(configuration=config, aliases_path=root / ALIASES, **kwargs)
        if config is not None else FAQRetriever.load(settings=settings, **kwargs)
    )
    details = []
    violations = Counter()
    for row in rows:
        result = engine.retrieve(row["text"], row["supplied_intent"])
        failures = contract_violations(result, kb)
        violations.update(failures)
        decision = outcome(row, result)
        details.append({
            **{field: row[field] for field in ("query_id", "supplied_intent", "case_type", "expected_action")},
            "faq_id": result["faq_id"], "status": result["status"], "score": result["score"],
            "outcome": decision, "contract_violations": failures,
            "error_category": error_category(row, result, decision, settings, kb),
        })
    return summarize(details, violations), details


def run_grid(root: Path) -> dict:
    manifest = check_dataset_files(root)
    rows = validation_rows(root)
    kb = canonical(root)
    validate_rows(rows, kb, disallowed_fingerprints(read_json(root / LOCAL / "development_exclusions.json")), split=True)
    baseline, _ = evaluate(root, rows, None)
    grid = []
    for similarity, margin, variant in product(GRID["similarity"], GRID["margin"], VARIANTS):
        config = V2Configuration(variant, similarity, margin)
        report, _ = evaluate(root, rows, config)
        grid.append({"settings": asdict(config), **{k: report[k] for k in ("counts", "metrics", "contract_violations")}})
    eligible = [item for item in grid if not item["contract_violations"]["affected_queries"]]
    selected, reason = choose_config(eligible)
    return {
        "dataset_manifest_sha256": file_hash(root / DATASET), "reference_date": REFERENCE_DATE.isoformat(),
        "support": manifest["summary"]["validation"], "protocol": PROTOCOL, "baseline": baseline,
        "grid": grid, "passing_configurations": sum(qualifies(item) for item in eligible),
        "selected": selected, "selection_status": reason,
    }


def select(root: Path) -> dict:
    if (root / FREEZE).exists():
        raise ValueError("Selection is closed after freezing. Use verify.")
    report = run_grid(root)
    seal_outputs({root / VALIDATION: json_bytes(report)})
    return report


def freeze_record(root: Path) -> dict:
    plan = check_plan(root)
    manifest = check_dataset_files(root)
    validation = read_json(root / VALIDATION)
    selected, reason = choose_config([r for r in validation["grid"] if not r["contract_violations"]["affected_queries"]])
    if (
        validation["dataset_manifest_sha256"] != file_hash(root / DATASET)
        or validation["selected"] != selected or validation["selection_status"] != reason
    ):
        raise ValueError("Selected FAQ V2 settings do not agree with the frozen validation")
    return {
        **plan, "preregistration_sha256": file_hash(root / PLAN), "dataset_manifest_sha256": file_hash(root / DATASET),
        "dataset_sha256": manifest["files_sha256"], "validation_sha256": file_hash(root / VALIDATION),
        "selected": selected["settings"], "selection_status": reason,
    }


def freeze(root: Path) -> dict:
    result = freeze_record(root)
    seal_outputs({root / FREEZE: json_bytes(result)})
    return result


def paired(baseline: list[dict], enhanced: list[dict]) -> dict:
    pairs = list(zip(baseline, enhanced, strict=True))
    if any(
        (left["query_id"], left["expected_action"]) != (right["query_id"], right["expected_action"])
        for left, right in pairs
    ):
        raise ValueError("Paired systems must evaluate the same labeled queries in the same order")
    transitions = Counter((left["outcome"], right["outcome"]) for left, right in pairs)
    return {
        "queries": len(pairs),
        "improved": sum(l not in CORRECT and r in CORRECT for l, r in transitions.elements()),
        "worsened": sum(l in CORRECT and r not in CORRECT for l, r in transitions.elements()),
        "both_correct_matches": transitions["correct_match", "correct_match"],
        "both_correct_abstentions": transitions["correct_abstention", "correct_abstention"],
        "remaining_v2_errors": sum(r not in CORRECT for _, r in transitions.elements()),
        "new_wrong_faq": sum(l not in INCORRECT_ACCEPT and r == "wrong_faq" for l, r in transitions.elements()),
        "new_unsafe_acceptance": sum(
            l not in INCORRECT_ACCEPT and r == "unsafe_acceptance" for l, r in transitions.elements()
        ),
        "transitions": {f"{l} -> {r}": n for (l, r), n in sorted(transitions.items())},
    }


def heldout(root: Path, *, verify: bool = False) -> dict:
    if not verify and (root / TEST).exists():
        raise ValueError("Held-out results exist. Use verify for replay.")
    locked = freeze_record(root)
    if (root / FREEZE).read_bytes() != json_bytes(locked):
        raise ValueError("V2 freeze differs from the validated selection or frozen inputs")
    manifest = validate_dataset(root)
    if verify and json_bytes(run_grid(root)) != (root / VALIDATION).read_bytes():
        raise ValueError("V2 validation grid does not reproduce")
    rows = load_rows(root / LOCAL / "test.csv")
    if any(row["split"] != "test" for row in rows):
        raise ValueError("Held-out run received records outside test")
    baseline, base_details = evaluate(root, rows, None)
    enhanced, v2_details = evaluate(root, rows, V2Configuration(**locked["selected"]))
    result = {
        "freeze_sha256": file_hash(root / FREEZE), "support": manifest["summary"]["test"],
        "reference_date": REFERENCE_DATE.isoformat(), "baseline": baseline, "v2": enhanced,
    }
    comparison = paired(base_details, v2_details)
    comparison.update({
        "freeze_sha256": result["freeze_sha256"],
        "paired_performance_gate_passed": bool(
            locked["selection_status"] == "criteria_met" and qualifies(enhanced)
            and enhanced["counts"]["C"] > baseline["counts"]["C"]
            and not enhanced["contract_violations"]["affected_queries"]
            and not comparison["new_wrong_faq"] and not comparison["new_unsafe_acceptance"]
        ),
    })
    outputs = {
        root / TEST: json_bytes(result), root / COMPARISON: json_bytes(comparison),
        root / LOCAL / "heldout_details.json": json_bytes({"baseline": base_details, "v2": v2_details}),
    }
    if verify:
        for path, data in outputs.items():
            if path.read_bytes() != data:
                raise ValueError(f"Frozen V2 output differs: {path.name}")
    else:
        seal_outputs(outputs)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preregister", "prepare", "validate", "select", "freeze", "test", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    commands = {
        "preregister": preregister, "prepare": prepare, "validate": validate_dataset,
        "select": select, "freeze": freeze, "test": heldout, "verify": lambda root: heldout(root, verify=True),
    }
    try:
        result = commands[args.command](args.root.resolve())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"FAQ V2 evaluation: {exc}\n")
    summary = next((result[k] for k in ("selected", "summary", "input_sha256") if k in result), None)
    if "v2" in result:
        summary = {name: result[name]["counts"] for name in ("baseline", "v2")}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
