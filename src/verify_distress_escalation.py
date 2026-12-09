"""Run fictional CPU checks and seal the Phase 3 routing configuration."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
from unittest.mock import patch

from . import distress_support, escalation

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path("tests/fixtures/distress_phase3.json")
REVIEW = Path("data/private/reviews/sukhchain/phase3")
ORIGINAL_FREEZE = Path("data/private/distress/phase3/escalation_freeze.json")
ORIGINAL_FREEZE_SHA256 = "599837b6662f7ad5b6c6474b2d7a6ac324f5801ed05320401585140dfe03ddb1"
FREEZE = Path("data/private/distress/phase3/escalation_freeze_v1_1.json")
SMOKE_NAME = "runtime-smoke-v1.1.json"
NEW_TESTS_NAME = "phase3-tests-v1.1.log"
FULL_TESTS_NAME = "tests-v1.1.log"
SOURCES = (
    "src/escalation.py", "src/distress_inference.py", "src/distress_support.py",
    "src/verify_distress_escalation.py", "tests/test_distress_escalation.py", FIXTURES.as_posix(),
)


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def run_smoke(root: Path = ROOT) -> dict:
    """Score only the explicitly authored Phase 3 functional cases."""
    rows = json.loads((root / FIXTURES).read_bytes())
    results = []

    def deny_network(*args, **kwargs):
        raise AssertionError("Socket access attempted during smoke verification")

    with patch.object(socket.socket, "connect", side_effect=deny_network) as connect, \
         patch.object(socket.socket, "connect_ex", side_effect=deny_network) as connect_ex, \
         patch.object(socket, "getaddrinfo", side_effect=deny_network) as lookup:
        for fixture in rows:
            text = fixture["text"] * fixture.get("repeat", 1) + fixture.get("suffix", "")
            result = escalation.detect_distress(text)
            if ((result["score"] is not None) != fixture["available"]
                    or result["keyword_match"] != fixture["keyword"]):
                raise ValueError(f"Functional smoke case failed: {fixture['id']}")
            expected = (not fixture.get("invalid", False)
                        and (fixture["keyword"] or result["label"] in (1, None)))
            if result["recommend_escalation"] != expected:
                raise ValueError(f"Functional routing failed: {fixture['id']}")
            urgent = escalation.get_urgent_support(text)
            if (urgent is not None) != fixture["urgent"]:
                raise ValueError(f"Functional urgent-resource selection failed: {fixture['id']}")
            results.append({"id": fixture["id"], **result, "urgent_support": urgent is not None})
        from .distress_inference import _cached_runtime

        info = _cached_runtime.cache_info()
        if info.misses != 1 or _cached_runtime().model.training:
            raise ValueError("Expected one CPU initialization in evaluation mode")
        if any(mock.call_count for mock in (connect, connect_ex, lookup)):
            raise ValueError("Unexpected network calls in runtime smoke")
    return {
        "device": "cpu", "scope": "separately authored fictional functional fixtures only",
        "fixture_sha256": _hash(root / FIXTURES),
        "successful_initializations": info.misses, "cached_runtime_reuses": info.hits,
        "network_attempts": 0, "cases": results,
    }


def configuration(root: Path = ROOT) -> dict:
    from .distress_inference import (
        ARTIFACT_DIR, FREEZE_SHA256, HEAD_SHA256, MAX_MODEL_CHARACTERS, MAX_SEQUENCE_LENGTH,
        RUNTIME_PACKAGES, _verified_freeze,
    )

    approved = _verified_freeze(ARTIFACT_DIR)
    if _hash(root / ORIGINAL_FREEZE) != ORIGINAL_FREEZE_SHA256:
        raise ValueError("Original Phase 3 freeze identity changed")
    return {
        "version": escalation.RULE_VERSION,
        "revision": {
            "supersedes": "1.0", "historical_freeze_sha256": ORIGINAL_FREEZE_SHA256,
            "reason": "Independent pre-evaluation technical review; no held-out data used.",
        },
        "source_sha256": {p: _hash(root / p) for p in SOURCES},
        "matching": {
            "inventory": escalation.PHRASES, "apostrophes_to_ascii": escalation.APOSTROPHES,
            "normalization": "NFKC, casefold, curly double quotes to ASCII, collapse horizontal whitespace",
            "boundaries": "Unicode word or apostrophe boundaries",
            "clause_break": escalation.CLAUSE_BREAK, "quoted": escalation.QUOTED,
            "quote_ownership": escalation.QUOTE_OWNERSHIP, "educational": escalation.EDUCATIONAL,
            "quotation_description": escalation.QUOTATION_DESCRIPTION,
            "reported_context": escalation.REPORTED_CONTEXT, "local_negation": escalation.LOCAL_NEGATION,
            "procedural_continuation_for_go_on": escalation.PROCEDURAL_CONTINUATION,
            "quote_prefix_window_chars": 256,
            "quote_suffix_window_chars": 256,
        },
        "urgent_resource_selection": {
            "helper": "src.escalation.get_urgent_support",
            "categories": sorted(escalation.URGENT_CATEGORIES),
            "template": "emergency_information",
            "effect": "User-controlled information only. Independent emergency action remains separate.",
        },
        "routing": [
            {"model": model, "keyword": keyword, "escalate": model != "negative" or keyword}
            for model in ("positive", "negative", "unavailable_valid") for keyword in (True, False)
        ] + [{"model": "invalid_input", "keyword": False, "escalate": False}],
        "runtime": {
            "model": approved["selected"]["model"], "threshold_inclusive": escalation.THRESHOLD,
            "model_char_limit": MAX_MODEL_CHARACTERS, "sequence_limit_including_special_tokens": MAX_SEQUENCE_LENGTH,
            "device": "cpu", "overflow": "no model score; full message phrase scan and conservative support fallback",
            "label_order": approved["label_order"], "preprocessing": approved["preprocessing"],
            "phase2_manifest_sha256": FREEZE_SHA256, "head_sha256": HEAD_SHA256,
            "snapshot": approved["encoder_snapshot"],
            "python": approved["environment"]["python"],
            "packages": {name: approved["environment"]["packages"][name] for name in RUNTIME_PACKAGES},
        },
        "resources": {key: asdict(value) for key, value in distress_support.RESOURCES.items()},
        "templates": {key: asdict(value) for key, value in distress_support.TEMPLATES.items()},
        "limitations": (
            "Synthetic development evidence only; no held-out scoring or independent human annotation.",
            "Finite English phrase list, heuristic scope, and uncalibrated model scores.",
            "Long messages and unavailable models route conservatively. Explicit emergency access is independent.",
        ),
    }


def _test_count(path: Path) -> int:
    content = path.read_bytes()
    text = content.decode("utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    counts = re.findall(r"\b(\d+) passed\b", text)
    if len(counts) != 1:
        raise ValueError(f"Missing unambiguous test summary: {path.name}")
    return int(counts[0])


def freeze_rules(root: Path = ROOT) -> dict:
    smoke_path = root / REVIEW / SMOKE_NAME
    smoke = json.loads(smoke_path.read_bytes())
    new_tests, full_tests = root / REVIEW / NEW_TESTS_NAME, root / REVIEW / FULL_TESTS_NAME
    if smoke["fixture_sha256"] != _hash(root / FIXTURES) or smoke["network_attempts"] != 0:
        raise ValueError("Runtime smoke evidence does not match the current fixtures")
    record = {
        "configuration": configuration(root),
        "development_evidence": {
            "functional_cases": len(smoke["cases"]), "phase3_tests_passed": _test_count(new_tests),
            "full_tests_passed": _test_count(full_tests),
            "sha256": {p.name: _hash(p) for p in (smoke_path, new_tests, full_tests)},
        },
    }
    output = root / FREEZE
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(record)
    try:
        with output.open("xb") as handle:
            handle.write(payload)
    except FileExistsError:
        if output.read_bytes() != payload:
            raise ValueError("Refusing to replace the frozen escalation configuration") from None
    return record


def verify_rules(root: Path = ROOT) -> None:
    frozen = json.loads((root / FREEZE).read_bytes())
    if _json_bytes(frozen["configuration"]) != _json_bytes(configuration(root)):
        raise ValueError("Escalation configuration differs from its freeze")
    for name, digest in frozen["development_evidence"]["sha256"].items():
        path = root / REVIEW / name
        if path.exists() and _hash(path) != digest:
            raise ValueError("Local development evidence differs from its freeze")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "freeze", "verify"))
    command = parser.parse_args().command
    if command == "smoke":
        print(_json_bytes(run_smoke()).decode("utf-8"), end="")
    elif command == "freeze":
        freeze_rules()
        print(f"Escalation configuration {escalation.RULE_VERSION} frozen at {FREEZE.as_posix()}.")
    else:
        verify_rules()
        print(f"Escalation configuration {escalation.RULE_VERSION} verified at {FREEZE.as_posix()}.")


if __name__ == "__main__":
    main()
