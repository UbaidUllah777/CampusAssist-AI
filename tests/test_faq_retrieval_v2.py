"""Exercise FAQ V2 with the fictional Phase 2 verification fixture."""

from datetime import timedelta
import json

import pytest

from src import faq_retrieval_v2 as v2
from src.data_preparation import digest, json_bytes
from test_faq_retrieval import BALANCE, CONSENT, HELD, PAYMENT, REVIEW_DAY, snapshot


FEE = "tuition_payments"
ALIAS = {
    "faq_id": "faq-015", "question": "Which channel takes mock campus fees?",
    "origin": "ai_authored_from_reviewed_scope", "rationale": "Fictional payment terminology.",
    "scope": "conditional", "anchor": "mock campus fees",
}
SECOND = ALIAS | {"question": "Where can I remit mock campus fees?"}


@pytest.fixture
def inventory(snapshot, tmp_path):
    path = tmp_path / "aliases.json"
    document = {
        "schema_version": 1, "aliases": [ALIAS.copy(), SECOND.copy()],
        "snapshot_sha256": {
            field: digest(snapshot[key].read_bytes())
            for field, key in (("kb", "kb_path"), ("decisions", "review_path"), ("scope", "scope_path"))
        },
    }
    path.write_bytes(json_bytes(document))
    return path, document


def engine(snapshot, path, variant="global", **kwargs):
    config = v2.V2Configuration(variant, 0.22, 0.03)
    return v2.FAQRetrieverV2.load(configuration=config, aliases_path=path, **snapshot, **kwargs)


@pytest.mark.parametrize("variant", v2.VARIANTS)
def test_canonical_and_alias_map_to_the_same_answer(snapshot, inventory, variant):
    path, _ = inventory
    first = engine(snapshot, path, variant, clock=lambda: REVIEW_DAY)
    second = engine(snapshot, path, variant, clock=lambda: REVIEW_DAY)
    for text in (PAYMENT, ALIAS["question"], "Which way should I send mock campus fees?"):
        result = first.retrieve(text, FEE)
        assert result == second.retrieve(text, FEE)
        assert set(result) == {"status", "faq_id", "answer", "score", "source_url"}
        assert (result["status"], result["faq_id"]) == ("matched", "faq-015")
        assert result["answer"] and result["source_url"].startswith("https://")


def test_margin_uses_distinct_faq_even_when_two_representations_tie(snapshot, inventory, monkeypatch):
    ranks = v2.rank_distinct(["faq-015", "faq-015", "faq-016", "faq-014"], [0.81, 0.81, 0.74, 0.74])
    assert ranks == [("faq-015", 0.81), ("faq-014", 0.74), ("faq-016", 0.74)]
    retriever = engine(snapshot, inventory[0], clock=lambda: REVIEW_DAY)
    monkeypatch.setattr(retriever, "_rank", lambda query: ranks)
    assert retriever.retrieve(PAYMENT, FEE)["status"] == "matched"


@pytest.mark.parametrize("damage", ["alias_duplicate", "canonical_duplicate", "missing_origin",
                                     "wrong_snapshot", "wrong_scope", "unknown_id", "invalid_anchor",
                                     "blocked_record", "missing_file", "corrupt_json"])
def test_invalid_inventory_is_rejected(snapshot, inventory, damage):
    path, document = inventory
    row = document["aliases"][0]
    if damage == "alias_duplicate":
        document["aliases"].append(row | {"question": row["question"].swapcase()})
    elif damage == "canonical_duplicate":
        row.update(question=PAYMENT, anchor="")
    elif damage == "missing_origin":
        del row["origin"]
    elif damage == "wrong_snapshot":
        document["snapshot_sha256"]["decisions"] = "0" * 64
    elif damage == "wrong_scope":
        row["scope"] = "unsupported"
    elif damage == "unknown_id":
        row["faq_id"] = "faq-999"
    elif damage == "invalid_anchor":
        row["anchor"] = "missing phrase"
    elif damage == "blocked_record":
        row.update(faq_id="faq-017", scope="unsupported")
    if damage == "missing_file":
        path.unlink()
    else:
        path.write_bytes(b"{" if damage == "corrupt_json" else json_bytes(document))
    with pytest.raises((ValueError, OSError)):
        engine(snapshot, path, clock=lambda: REVIEW_DAY)


@pytest.mark.parametrize(("question", "intent"), [
    (BALANCE, FEE), (HELD, "course_registration"), (CONSENT, "student_portal_access"),
    ("Where can I download the receipt for my mock campus fees?", FEE),
    ("Where do I get proof of payment for practice tuition?", FEE),
    ("Where can I print the proof that my practice tuition payment posted?", FEE),
    ("Can I request a practice tuition payment schedule if my study permit is expired?", FEE),
    ("Can I request a practice tuition payment schedule for Winter '24?", FEE),
    ("Can I request a practice tuition payment schedule for this term?", FEE),
    ("Am I eligible for full-time OSAP?", "financial_aid_awards"),
    ("How much will I be refunded if I file a refund request?", "refunds_withdrawals"),
    ("How do I pay practice tuition fees, book a flight?", FEE),
    ("How do I pay practice tuition fees and tell me a joke?", FEE),
    ("How do I pay practice tuition fees, then print my boarding pass?", FEE),
    (PAYMENT, "student_portal_access"),
])
def test_protected_requests_abstain_in_both_variants(snapshot, inventory, question, intent):
    for variant in v2.VARIANTS:
        result = engine(snapshot, inventory[0], variant, clock=lambda: REVIEW_DAY).retrieve(question, intent)
        assert result["status"] != "matched"
        assert result["answer"] is None and result["source_url"] is None


def test_staleness_is_rechecked_without_refitting(snapshot, inventory):
    now = [REVIEW_DAY]
    retriever = engine(snapshot, inventory[0], clock=lambda: now[0])
    assert retriever.retrieve(PAYMENT, FEE)["status"] == "matched"
    now[0] += timedelta(days=91)
    assert retriever.retrieve(PAYMENT, FEE)["status"] == "unverified"


def test_invalid_source_and_unavailable_public_configuration_fail_closed(snapshot, inventory, monkeypatch, tmp_path):
    decisions = json.loads(snapshot["review_path"].read_bytes())
    decisions["records"]["faq-015"]["sources"][0]["url"] = "https://example.invalid/fictional"
    snapshot["review_path"].write_bytes(json_bytes(decisions))
    with pytest.raises(ValueError):
        engine(snapshot, inventory[0], clock=lambda: REVIEW_DAY)
    monkeypatch.setattr(v2, "FREEZE", tmp_path / "missing.json")
    v2._default_retriever.cache_clear()
    try:
        assert v2.retrieve_faq(PAYMENT, FEE) == v2.abstain("no_match")
    finally:
        v2._default_retriever.cache_clear()


def test_frozen_alias_checksum_is_enforced(snapshot, inventory):
    with pytest.raises(ValueError, match="frozen inventory"):
        v2.FAQRetrieverV2.load(
            configuration=v2.V2Configuration("global", 0.22, 0.03), aliases_path=inventory[0],
            aliases_sha256="0" * 64, clock=lambda: REVIEW_DAY, **snapshot,
        )


def test_close_incompatible_leader_cannot_override_explicit_scope(snapshot, inventory, monkeypatch):
    retriever = engine(snapshot, inventory[0], "intent_aware", clock=lambda: REVIEW_DAY)
    # An anchored registration leader conflicts with the supplied payment intent.
    monkeypatch.setattr(retriever, "_rank", lambda q: [("faq-020", 0.57), ("faq-015", 0.56), ("faq-016", 0.10)])
    result = retriever.retrieve("Could I schedule laboratory sessions?", FEE)
    assert result["status"] == "low_match"
    assert result["faq_id"] == "faq-020"
