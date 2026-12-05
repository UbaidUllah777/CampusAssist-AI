"""Test retrieval with fictional policies and an actual local TF-IDF index."""

from datetime import date
import json
from math import inf, nan, nextafter

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from src import faq_retrieval as retrieval
from src.data_preparation import DEFERRED_FAQ_LABEL, FAQ_FIELDS, csv_bytes, digest, json_bytes
from src.faq_knowledge_base import CANONICAL_IDS, VERIFIED, build


REVIEW_DAY = date(2026, 12, 4)
PAYMENT = "How do I pay practice tuition fees?"
POSTING = "Where can I check whether my practice tuition payment posted?"
SCHEDULE = "Can I request a practice tuition payment schedule?"
CONSENT = "How can I authorize someone to receive my fictional student information?"
BALANCE = "How much did I owe for Winter 2024?"
HELD = "How do I pay for a course on Held Enrolment?"
TIMETABLE = "How do I view my practice timetable in the student portal?"
OSAP = "What are the general eligibility requirements for full-time OSAP?"
REFUND = "How do I submit a fictional refund request?"
PORTAL = "How do I sign in to the student portal?"


def rule(anchors, *, exclusions=(), blocks=(), through=None, periods=None):
    return {
        "anchors": list(anchors), "exclusions": list(exclusions), "blocked_topics": list(blocks),
        "valid_through": through, "periods": periods or {},
    }


@pytest.fixture
def snapshot(tmp_path):
    cases = {
        "faq-001": (OSAP, "financial_aid_awards", VERIFIED, rule(["full time osap"])),
        "faq-003": ("How do I apply for fictional OSAP?", "financial_aid_awards", VERIFIED, rule(
            ["apply for fictional osap"], exclusions=["i live in", "i reside in"],
        )),
        "faq-012": (CONSENT, DEFERRED_FAQ_LABEL, VERIFIED, rule(["authorize someone"], blocks=["authorize someone"])),
        "faq-013": (PORTAL, "student_portal_access", VERIFIED, rule(["sign in to the student portal"])),
        "faq-014": (POSTING, "tuition_payments", VERIFIED, rule(
            ["payment posted"], blocks=["receipt", "receipts", "download proof", "proof of payment", "print the proof", "document proving"],
        )),
        "faq-015": (PAYMENT, "tuition_payments", VERIFIED, rule(["pay practice tuition fees"])),
        "faq-016": (SCHEDULE, "tuition_payments", VERIFIED, rule(
            ["payment schedule"], exclusions=["study permit is expired", "sponsored"],
            through="2027-04-24", periods={"winter 2027": "2027-04-24"},
        )),
        "faq-017": (BALANCE, "tuition_payments", "retired", rule(
            ["winter 2024"], blocks=["how much did i owe", "my tuition balance"],
        )),
        "faq-018": (REFUND, "refunds_withdrawals", VERIFIED, rule(["refund request"])),
        "faq-020": ("How do I schedule laboratory sessions?", "course_registration", VERIFIED, rule(["laboratory sessions"])),
        "faq-021": ("How do I schedule library sessions?", "course_registration", VERIFIED, rule(["library sessions"])),
        "faq-022": (HELD, "course_registration", "historical_unverified", rule(
            ["held enrolment"], blocks=["held enrolment", "held enrollment"],
        )),
        "faq-024": (TIMETABLE, "timetable_access", VERIFIED, rule(["view my practice timetable"])),
    }
    historical = []
    decisions = {}
    rules = {}
    for number, faq_id in enumerate(CANONICAL_IDS, 1):
        unused = f"placeholder{number:02d}"
        question, intent, status, scope_rule = cases.get(faq_id, (
            f"Archive label {unused}?", "course_registration", "historical_unverified", rule([unused]),
        ))
        historical_status = "conflicting" if faq_id == "faq-016" else "historical_unverified"
        historical.append({
            "faq_id": faq_id, "question": question, "answer": "Fictional historical answer.",
            "intent": intent, "source_document": "RO_FAQ_Winter_2024.pdf", "source_page": "1",
            "source_url": "", "verification_status": historical_status, "verified_on": "",
        })
        sources = [{
            "title": "Fictional offline test source", "url": "https://www.conestogac.on.ca/fictional-test-policy",
            "section": "Test scope", "evidence": "Fictional test evidence.", "effective_context": None,
        }]
        references = [{"document": "RO_FAQ_Winter_2024.pdf", "page": 1}]
        if historical_status == "conflicting":
            sources.append(sources[0] | {"url": "https://www.ontario.ca/fictional-test-policy"})
            references.append({"document": "Student_Fees_FAQ_Winter_2024.pdf", "page": 1})
        decisions[faq_id] = {
            "topic": "Fictional test topic", "question": question,
            "answer": "The fictional schedule requires a registered participant and a posted deposit."
                if faq_id == "faq-016" else f"Fictional reviewed answer for {faq_id}.",
            "status": status, "checked_on": REVIEW_DAY.isoformat(), "original_status": historical_status,
            "historical_references": references, "sources": sources,
            "scope_type": "deferred" if intent == DEFERRED_FAQ_LABEL else "conditional" if status == VERIFIED else "unsupported",
            "eligibility": "Fictional test conditions.", "scope": "Offline tests only.",
            "limitations": "Fictional policy, general guidance only.", "differences": "Fictional changes.",
            "justification": "Test fixture.", "redistribution": "Fictional data only.",
            "policy_changed": False,
            "conflict_resolution": "resolved" if historical_status == "conflicting" else "none",
        }
        rules[faq_id] = scope_rule

    paths = {name: tmp_path / filename for name, filename in (
        ("seed_path", "seed.csv"), ("kb_path", "kb.csv"), ("review_path", "review.json"), ("scope_path", "scope.json"),
    )}
    paths["seed_path"].write_bytes(csv_bytes(historical, FAQ_FIELDS))
    paths["review_path"].write_bytes(json_bytes({"schema_version": 1, "records": decisions}))
    paths["scope_path"].write_bytes(json_bytes({
        "schema_version": 1, "decisions_sha256": digest(paths["review_path"].read_bytes()), "rules": rules,
    }))
    rebuild(paths)
    return paths


def rebuild(paths):
    rows, _ = build(paths["seed_path"], paths["review_path"], today=REVIEW_DAY)
    paths["kb_path"].write_bytes(csv_bytes(rows, FAQ_FIELDS))


def assert_abstains(result, status, faq_id=None):
    assert set(result) == {"status", "faq_id", "answer", "score", "source_url"}
    assert result["status"] == status
    assert result["faq_id"] == faq_id
    assert result["answer"] is None and result["source_url"] is None
    assert result["score"] is None if faq_id is None else 0 <= result["score"] <= 1


@pytest.mark.parametrize(("query", "intent", "faq_id"), [
    (PAYMENT, "tuition_payments", "faq-015"),
    (POSTING, "tuition_payments", "faq-014"),
    (TIMETABLE, "timetable_access", "faq-024"),
    (PORTAL, "student_portal_access", "faq-013"),
    (OSAP, "financial_aid_awards", "faq-001"),
])
def test_returns_verified_in_intent_answer(snapshot, query, intent, faq_id):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    result = engine.retrieve(query, intent)
    assert set(result) == {"status", "faq_id", "answer", "score", "source_url"}
    assert result["status"] == "matched" and result["faq_id"] == faq_id
    assert result["score"] == pytest.approx(1.0)
    assert result["answer"] == f"Fictional reviewed answer for {faq_id}."
    assert result["source_url"] == "https://www.conestogac.on.ca/fictional-test-policy"


@pytest.mark.parametrize(("text", "intent"), [
    (None, "tuition_payments"), (12, "tuition_payments"), (" \t", "tuition_payments"),
    ("?!—", "tuition_payments"), (PAYMENT, None), (PAYMENT, "unknown"),
    (CONSENT, DEFERRED_FAQ_LABEL), ("quasar nebula", "tuition_payments"),
])
def test_missing_invalid_or_zero_overlap_are_empty(snapshot, text, intent):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    assert_abstains(engine.retrieve(text, intent), "no_match")


def test_wrong_intent_and_weak_matches_are_rejected(snapshot):
    engine = retrieval.FAQRetriever.load(
        **snapshot, clock=lambda: REVIEW_DAY, settings=retrieval.RetrievalSettings(min_similarity=0.95),
    )
    assert_abstains(engine.retrieve(PAYMENT, "course_registration"), "low_match", "faq-015")
    assert_abstains(engine.retrieve("Pay practice tuition fees", "tuition_payments"), "low_match", "faq-015")


def test_similarity_and_margin_boundaries_are_inclusive(snapshot):
    query = "Pay practice tuition fees"
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    vector = engine._vectorizer.transform([retrieval.duplicate_key(query)])
    scores = sorted(map(float, retrieval.cosine_similarity(vector, engine._vectors)[0]), reverse=True)
    score, margin = scores[0], scores[0] - scores[1]
    for minimum, gap, status in (
        (score, margin, "matched"),
        (nextafter(score, 1.0), margin, "low_match"),
        (score, nextafter(margin, 1.0), "low_match"),
    ):
        engine = retrieval.FAQRetriever.load(
            **snapshot, clock=lambda: REVIEW_DAY, settings=retrieval.RetrievalSettings(minimum, gap),
        )
        assert engine.retrieve(query, "tuition_payments")["status"] == status


@pytest.mark.parametrize(("field", "value"), [
    ("min_similarity", nan), ("min_similarity", 0), ("min_similarity", True),
    ("min_margin", inf), ("min_margin", -0.1), ("max_review_age_days", -1), ("max_review_age_days", inf),
])
def test_invalid_settings_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        retrieval.RetrievalSettings(**{field: value})


def test_exact_tie_keeps_stable_id_without_serving(snapshot):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    query = "How do I schedule sessions?"
    first = engine.retrieve(query, "course_registration")
    assert_abstains(first, "low_match", "faq-020")
    assert engine.retrieve(query, "course_registration") == first


def test_separable_topics_are_rejected(snapshot):
    engine = retrieval.FAQRetriever.load(
        **snapshot, clock=lambda: REVIEW_DAY, settings=retrieval.RetrievalSettings(min_margin=0.001),
    )
    query = "How do I pay practice tuition fees and view my practice timetable in the student portal?"
    result = engine.retrieve(query, "timetable_access")
    assert_abstains(result, "low_match", "faq-024")
    assert engine.retrieve(TIMETABLE, "timetable_access")["status"] == "matched"


@pytest.mark.parametrize(("query", "intent", "faq_id"), [
    ("How do I pay practice tuition fees and book a flight?", "tuition_payments", "faq-015"),
    ("How do I pay practice tuition fees? Tell me a joke.", "tuition_payments", "faq-015"),
    ("How do I pay practice tuition fees and tell me a joke?", "tuition_payments", "faq-015"),
    ("How do I pay practice tuition fees, book a flight?", "tuition_payments", "faq-015"),
    (
        "Where can I check whether my practice tuition payment posted and obtain a confirmation letter?",
        "tuition_payments", "faq-014",
    ),
    ("How do I pay practice tuition fees? Please explain the weather.", "tuition_payments", "faq-015"),
    (
        "Where can I check whether my practice tuition payment posted and print a confirmation letter?",
        "tuition_payments", "faq-014",
    ),
    (
        "How do I submit a fictional refund request and tell me whether I qualify for a refund?",
        "refunds_withdrawals", "faq-018",
    ),
])
def test_explicit_second_request_without_supported_topic_is_rejected(snapshot, query, intent, faq_id):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    assert_abstains(engine.retrieve(query, intent), "low_match", faq_id)


@pytest.mark.parametrize(("query", "faq_id"), [
    ("How do I pay practice tuition fees by debit card, web banking or Flywire?", "faq-015"),
    ("Can I request a practice tuition payment schedule, and where are the payment schedule rules?", "faq-016"),
])
def test_payment_details_within_one_topic_still_match(snapshot, query, faq_id):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    result = engine.retrieve(query, "tuition_payments")
    assert result["status"] == "matched" and result["faq_id"] == faq_id


@pytest.mark.parametrize("period", [
    "24/25", "24-25", "autumn 24", "Autumn 2024", "academic year 24/25", "2024-25", "Winter 2024",
])
def test_unsupported_academic_periods_do_not_return_payment_schedule(snapshot, period):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    query = f"Can I request a practice tuition payment schedule for {period}?"
    assert_abstains(engine.retrieve(query, "tuition_payments"), "unverified", "faq-016")


@pytest.mark.parametrize("amount", ["50%", "50–75%", "50-75 percent"])
def test_invoice_percentages_are_not_treated_as_unknown_academic_periods(snapshot, amount):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    query = f"Can I request a practice tuition payment schedule with {amount} of the invoice posted?"
    result = engine.retrieve(query, "tuition_payments")
    assert result["status"] == "matched" and result["faq_id"] == "faq-016"


@pytest.mark.parametrize(("text", "intent", "faq_id"), [
    (HELD, "course_registration", "faq-022"),
    ("What is the held enrollment course payment schedule?", "tuition_payments", "faq-022"),
    (BALANCE, "tuition_payments", "faq-017"),
    ("Can you show my tuition balance?", "tuition_payments", "faq-017"),
    (CONSENT, "student_portal_access", "faq-012"),
    ("Where can I download my tuition payment receipt?", "tuition_payments", "faq-014"),
    ("Where can I download proof that my practice tuition payment posted?", "tuition_payments", "faq-014"),
    ("Where can I print the proof that my practice tuition payment posted?", "tuition_payments", "faq-014"),
    ("Where can I get a document proving that my practice tuition payment posted?", "tuition_payments", "faq-014"),
    ("Can I request a practice tuition payment schedule if my study permit is expired?", "tuition_payments", "faq-016"),
    ("Can I request a practice tuition payment schedule if I don't have a Canadian address?", "tuition_payments", "faq-016"),
    ("Can I request a practice tuition payment schedule for Winter '24?", "tuition_payments", "faq-016"),
    ("Can I request a practice tuition payment schedule for W24?", "tuition_payments", "faq-016"),
    ("Can I request a practice tuition payment schedule for winter of 24?", "tuition_payments", "faq-016"),
    ("Can I request a sponsored practice tuition payment schedule?", "tuition_payments", "faq-016"),
    ("Am I eligible for full-time OSAP?", "financial_aid_awards", "faq-001"),
    ("Would I be eligible for full-time OSAP?", "financial_aid_awards", "faq-001"),
    (
        "What are the general eligibility requirements for full-time OSAP for someone with my circumstances?",
        "financial_aid_awards", "faq-001",
    ),
    ("I live in a different province. How do I apply for fictional OSAP?", "financial_aid_awards", "faq-003"),
    ("Can I get a refund if I submit a fictional refund request?", "refunds_withdrawals", "faq-018"),
    ("How do I submit a fictional refund request to find out whether I'll get a refund?", "refunds_withdrawals", "faq-018"),
    ("How do I submit a fictional refund request to find out whether I qualify for a refund?", "refunds_withdrawals", "faq-018"),
])
def test_unsupported_topics_and_individual_decisions_are_never_answered(snapshot, text, intent, faq_id):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    assert_abstains(engine.retrieve(text, intent), "unverified", faq_id)


@pytest.mark.parametrize("faq_id,query,intent", [
    ("faq-012", CONSENT, "student_portal_access"),
    ("faq-017", BALANCE, "tuition_payments"),
    ("faq-022", HELD, "course_registration"),
])
def test_top_ranked_unservable_record_blocks_runner_up_even_without_a_phrase_rule(snapshot, faq_id, query, intent):
    scope = json.loads(snapshot["scope_path"].read_bytes())
    scope["rules"][faq_id]["blocked_topics"] = []
    snapshot["scope_path"].write_bytes(json_bytes(scope))
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)
    result = engine.retrieve(query, intent)
    assert_abstains(result, "unverified", faq_id)
    assert result["score"] == pytest.approx(1.0)


def test_scope_review_age_and_term_rechecked_without_refitting(snapshot):
    now = [REVIEW_DAY]
    engine = retrieval.FAQRetriever.load(
        **snapshot, clock=lambda: now[0], settings=retrieval.RetrievalSettings(max_review_age_days=300),
    )
    result = engine.retrieve("Can I request a practice tuition payment schedule for Winter 2027?", "tuition_payments")
    assert result["status"] == "matched"
    assert "registered participant and a posted deposit" in result["answer"]
    assert_abstains(engine.retrieve(
        "Can I request a practice tuition payment schedule for Spring 2027?", "tuition_payments",
    ), "unverified", "faq-016")
    now[0] = date(2027, 4, 25)
    assert_abstains(engine.retrieve(SCHEDULE, "tuition_payments"), "unverified", "faq-016")
    assert engine.retrieve(PAYMENT, "tuition_payments")["status"] == "matched"
    now[0] = date(2027, 10, 1)
    assert_abstains(engine.retrieve(PAYMENT, "tuition_payments"), "unverified", "faq-015")


def test_scope_constructor_snapshots_mutable_inputs():
    anchors = ["payment schedule"]
    periods = {"winter 2027": date(2027, 1, 1)}
    scope = retrieval.ScopeRule(anchors, (), (), date(2027, 4, 24), periods)
    anchors.clear()
    periods.clear()
    assert scope.allows("payment schedule winter 2027", REVIEW_DAY)
    with pytest.raises(TypeError):
        scope.periods["winter 2027"] = date(2026, 12, 1)


def use_snapshot(monkeypatch, snapshot):
    load = retrieval.FAQRetriever.load
    monkeypatch.setattr(retrieval.FAQRetriever, "load", staticmethod(lambda: load(**snapshot, clock=lambda: REVIEW_DAY)))


@pytest.fixture(autouse=True)
def clear_default_retriever():
    retrieval._default_retriever.cache_clear()
    yield
    retrieval._default_retriever.cache_clear()


@pytest.mark.parametrize(("file", "damage"), [
    ("kb_path", "missing"),
    ("kb_path", "corrupt"),
    ("review_path", "missing"),
    ("review_path", "corrupt"),
    ("review_path", "missing eligibility"),
    ("review_path", "unsafe URL"),
    ("scope_path", "missing"),
    ("scope_path", "corrupt"),
    ("scope_path", "wrong digest"),
])
def test_public_entry_point_fails_closed_on_bad_local_data(snapshot, monkeypatch, file, damage):
    path = snapshot[file]
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_text("{broken", encoding="utf-8")
    else:
        data = json.loads(path.read_bytes())
        if damage == "missing eligibility":
            data["records"]["faq-015"].pop("eligibility")
        elif damage == "unsafe URL":
            data["records"]["faq-015"]["sources"][0]["url"] = "https://www.conestogac.on.ca.evil.example/path"
        else:
            data["decisions_sha256"] = "0" * 64
        path.write_bytes(json_bytes(data))
    use_snapshot(monkeypatch, snapshot)
    assert_abstains(retrieval.retrieve_faq(PAYMENT, "tuition_payments"), "no_match")


def test_empty_vocabulary_never_uses_historical_fallback(snapshot, monkeypatch):
    reviews = json.loads(snapshot["review_path"].read_bytes())
    for index, review in enumerate(reviews["records"].values()):
        review["question"] = chr(ord("a") + index)
    snapshot["review_path"].write_bytes(json_bytes(reviews))
    scope = json.loads(snapshot["scope_path"].read_bytes())
    scope["decisions_sha256"] = digest(snapshot["review_path"].read_bytes())
    snapshot["scope_path"].write_bytes(json_bytes(scope))
    rebuild(snapshot)
    use_snapshot(monkeypatch, snapshot)
    assert_abstains(retrieval.retrieve_faq(PAYMENT, "tuition_payments"), "no_match")


def test_expected_transformation_error_abstains(snapshot, monkeypatch):
    engine = retrieval.FAQRetriever.load(**snapshot, clock=lambda: REVIEW_DAY)

    def failed_transform(_):
        raise ValueError("Controlled test failure")

    monkeypatch.setattr(engine._vectorizer, "transform", failed_transform)
    assert_abstains(engine.retrieve(PAYMENT, "tuition_payments"), "no_match")


def test_fitted_state_reused_and_reloads_after_update(snapshot, monkeypatch):
    use_snapshot(monkeypatch, snapshot)
    actual_fit = TfidfVectorizer.fit_transform
    fits = []

    def count_fit(vectorizer, *args, **kwargs):
        fits.append(vectorizer)
        return actual_fit(vectorizer, *args, **kwargs)

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", count_fit)
    result = retrieval.retrieve_faq(PAYMENT, "tuition_payments")
    assert result["status"] == "matched"
    original_answer = result["answer"]
    result["answer"] = "Caller changed its own result."
    assert retrieval.retrieve_faq(PAYMENT, "tuition_payments")["answer"] == original_answer
    assert retrieval.retrieve_faq(TIMETABLE, "timetable_access")["status"] == "matched"
    assert len(fits) == 1
    scope_path = snapshot["scope_path"]
    rules = scope_path.read_bytes()
    scope_path.unlink()
    assert not retrieval.reload_faq_retriever()
    assert_abstains(retrieval.retrieve_faq(PAYMENT, "tuition_payments"), "no_match")
    assert len(fits) == 1
    scope_path.write_bytes(rules)
    assert retrieval.reload_faq_retriever()
    assert retrieval.retrieve_faq(PAYMENT, "tuition_payments")["status"] == "matched"
    assert len(fits) == 2
