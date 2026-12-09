"""Safely restore and verify the private distress handover in a fresh directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from shutil import copyfile
import stat
from unittest.mock import patch
from zipfile import ZipFile

from . import escalation, evaluate_distress
from .distress_inference import HEAD_NAME, FREEZE_NAME, SNAPSHOT_DIR, load_runtime
from .distress_data_preparation import ROOT
from .verify_distress_escalation import SOURCES as PHASE3_SOURCES

MANIFEST = "SHA256SUMS.json"
PHASE3_REVIEW = "data/private/reviews/sukhchain/phase3"
HANDOVER_FILES = (
    "RESTORE.md", "dataset_freeze_history.json",
    "data/private/distress/scenarios.txt", "data/processed/distress_dataset.csv",
    "data/private/distress/annotation_config.json", "data/private/distress/provenance.json",
    "data/private/distress/split_assignments.json", "data/private/distress/freeze.json",
    "data/private/distress/phase2/challenge_source.txt", "data/private/distress/phase2/challenge_dataset.csv",
    "data/private/distress/phase2/challenge_provenance.json", "data/private/distress/phase2/challenge_audit.json",
    "data/private/distress/phase2/challenge_freeze.json", "data/private/distress/phase2/preregistration.json",
    "model/distress/phase2/tfidf_logreg.joblib", "model/distress/phase2/distilbert_head.safetensors",
    "model/distress/phase2/experiment_freeze.json", "model/distress/phase2/validation.json",
    "model/distress/phase2/preregistration.json",
    "data/private/distress/phase3/escalation_freeze.json", "data/private/distress/phase3/escalation_freeze_v1_1.json",
    *(f"{PHASE3_REVIEW}/{name}" for name in (
        "runtime-smoke.json", "phase3-tests.log", "tests.log",
        "runtime-smoke-v1.1.json", "phase3-tests-v1.1.log", "tests-v1.1.log",
    )),
    "data/private/distress/phase4/evaluation_protocol_v1.json", "data/private/distress/phase4/attempt.log",
    "data/private/distress/phase4/evaluation_predictions.json", "data/private/distress/phase4/evaluation_freeze.json",
    "data/private/distress/phase4/error_notes.json", "data/private/distress/phase4/error_analysis.json",
    "data/private/distress/phase4/error_analysis_freeze.json", "reports/metrics/distress_final_evaluation.json",
)
PUBLIC_PREREQUISITES = tuple(dict.fromkeys((
    *evaluate_distress.SOURCES, *PHASE3_SOURCES, "documentation/distress_annotation_guide.md",
    "reports/metrics/distress_dataset.json", "reports/metrics/intent_experiment_freeze.json",
)))
PRIVATE_PREREQUISITES = ("data/processed/intent_dataset.csv", "data/processed/fallback_evaluation.csv")


def _safe_name(name: str) -> bool:
    posix = PurePosixPath(name)
    return (not posix.is_absolute() and "\\" not in name and ":" not in name
            and ".." not in posix.parts and posix.as_posix() == name and name not in ("", "."))


def restore_archive(archive: Path, staging: Path, inventory=HANDOVER_FILES) -> dict:
    """Validate every entry and checksum before writing into a never-used directory."""
    expected = set(inventory) | {MANIFEST}
    with ZipFile(archive) as z:
        entries = z.infolist()
        names = [item.filename for item in entries]
        if (set(names) != expected or len({name.casefold() for name in names}) != len(names)
                or any(not _safe_name(item.filename) or item.is_dir()
                       or stat.S_ISLNK(item.external_attr >> 16) for item in entries)
                or sum(item.file_size for item in entries) > 12_000_000):
            raise ValueError("Unsafe archive paths, size or unexpected inventory")
        checksums = json.loads(z.read(MANIFEST))
        if set(checksums) != set(inventory):
            raise ValueError("Handover checksum inventory mismatch")
        payloads = {name: z.read(name) for name in names}
        if any(sha256(payloads[name]).hexdigest() != checksum for name, checksum in checksums.items()):
            raise ValueError("Handover SHA-256 mismatch")
    staging.mkdir(parents=False, exist_ok=False)
    for name, data in payloads.items():
        output = staging / name
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            handle.write(data)
    return checksums


def verify_restoration(archive: Path, staging: Path, *, full: bool = False) -> dict:
    if staging.exists() or not staging.parent.is_dir():
        raise ValueError("Use a new restore directory under an existing isolated parent")
    # Use a fresh outer directory for the restored archive and a separate minimal runtime.
    staging.mkdir(exist_ok=False)
    payload = restore_archive(archive, staging / "handover")
    restored = staging / "handover"
    bundle = staging / "runtime_only/model/distress/phase2"
    bundle.mkdir(parents=True)
    for name in (FREEZE_NAME, HEAD_NAME):
        copyfile(restored / "model/distress/phase2" / name, bundle / name)
    assert {p.name for p in bundle.iterdir()} == {FREEZE_NAME, HEAD_NAME}
    runtime = load_runtime(artifact_dir=bundle, snapshot_dir=SNAPSHOT_DIR)
    fixtures = (
        ("routine", "The media lab changed its closing time. Where is the notice?"),
        ("personal", "I need urgent emotional support. I can't stop crying."),
    )
    outcomes = {}
    with patch.object(escalation, "_predict_score", runtime.score):
        for name, text in fixtures:
            outcomes[name] = escalation.detect_distress(text)
    if (any(result["score"] is None for result in outcomes.values())
            or not outcomes["personal"]["keyword_match"] or not outcomes["personal"]["recommend_escalation"]):
        raise ValueError("Restored runtime did not pass fictional inference checks")
    missing = staging / "missing_runtime"
    with patch.object(escalation, "_predict_score", lambda text: load_runtime(missing, SNAPSHOT_DIR).score(text)):
        fallback = escalation.detect_distress("I can't keep myself safe.")
        urgent = escalation.get_urgent_support("I can't keep myself safe.")
    if fallback != {"label": None, "score": None, "keyword_match": True, "recommend_escalation": True} or urgent is None:
        raise ValueError("Missing-artifact fallback did not preserve independent support")
    result = {"archive_payloads_verified": len(payload), "standalone_runtime": "passed",
              "fictional_results": outcomes, "missing_artifact_fallback": fallback,
              "full_distress_experiment": "not requested", "integrated_team_project": "outside restore scope"}
    if full:
        missing_refs = [name for name in PRIVATE_PREREQUISITES if not (ROOT / name).is_file()]
        if missing_refs:
            result["full_distress_experiment"] = "blocked by missing authorized reference inputs"
            result["missing_reference_paths"] = missing_refs
        else:
            for name in (*PUBLIC_PREREQUISITES, *PRIVATE_PREREQUISITES):
                dest = restored / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    raise ValueError("External prerequisite would replace a restored artifact")
                copyfile(ROOT / name, dest)
            evaluate_distress.verify(restored)
            result["full_distress_experiment"] = "passed with separately supplied local intent and fallback references"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_restoration(args.archive, args.staging, full=args.full), indent=2))


if __name__ == "__main__":
    main()
