"""Verify the routing contract using fictional inputs and component stubs."""

from dataclasses import replace
from datetime import date, timedelta
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src import chatbot, escalation, faq_retrieval, inference
from src.distress_support import RESOURCES, TEMPLATES


GUIDED_INTENT = "financial_aid_awards"
GUIDED_QUESTION = chatbot.GUIDED_FAQ_QUESTIONS[GUIDED_INTENT]
OFFICIAL_SOURCE = "https://www.ontario.ca/page/osap"
MATCH = {
    "status": "matched",
    "faq_id": "faq-003",
    "answer": "Fictional verified fixture.",
    "score": 0.75,
    "source_url": OFFICIAL_SOURCE,
}


@pytest.fixture
def components(monkeypatch):
    distress_score = Mock(return_value=0.1)
    predict_intent = Mock(return_value={
        "intent": GUIDED_INTENT, "score": 0.30, "recommend_fallback": False,
    })
    retrieve_faq = Mock(return_value=MATCH)
    monkeypatch.setattr(escalation, "_predict_score", distress_score)
    monkeypatch.setattr(inference, "predict_intent", predict_intent)
    monkeypatch.setattr(faq_retrieval, "retrieve_faq", retrieve_faq)
    return distress_score, predict_intent, retrieve_faq


def test_emergency_action_works_without_model_or_faq_imports():
    script = """
import sys

for name in ('torch', 'sklearn', 'pypdf', 'src.inference', 'src.faq_retrieval'):
    sys.modules[name] = None

from src.chatbot import compose_response
from src.distress_support import RESOURCES, TEMPLATES

result = compose_response(object(), emergency_requested=True, faq_topic='financial_aid_awards')
assert result == {
    'route': 'emergency',
    'message': TEMPLATES['emergency_information'].message,
    'source_url': None,
    'support_url': RESOURCES['emergency'].url,
}
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("text", [None, 0, [], "", " \r\n ", "?? ‽"])
def test_invalid_or_blank_actions_clarify_without_checking_components(components, text):
    assert chatbot.compose_response(text)["route"] == "clarify"
    for component in components:
        component.assert_not_called()


def test_guided_choice_uses_all_existing_components_and_returns_verified_source(components):
    distress_score, predict_intent, retrieve_faq = components
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)

    assert result == {
        "route": "faq", "message": MATCH["answer"], "source_url": OFFICIAL_SOURCE, "support_url": None,
        "faq_id": "faq-003",
    }
    distress_score.assert_called_once_with(GUIDED_QUESTION)
    predict_intent.assert_called_once_with(GUIDED_QUESTION)
    retrieve_faq.assert_called_once_with(GUIDED_QUESTION, GUIDED_INTENT)


@pytest.mark.parametrize(("text", "predicted_intent", "score"), [
    ("how to apply for admission", GUIDED_INTENT, 0.44),
    ("Hello", GUIDED_INTENT, 0.34),
    ("I want a refund", "tuition_payments", 0.63),
    ("i want Refunds and Tuition payments", "tuition_payments", 0.29),
    ("What is the weather today?", GUIDED_INTENT, 0.89),
    ("How can I pay tuition with crypto?", "tuition_payments", 0.85),
    ("Where do I see my schedule and download my fee receipt?", "timetable_access", 0.95),
])
def test_typing_never_turns_a_predicted_intent_into_a_named_suggestion(
    components, text, predicted_intent, score,
):
    distress_score, predict_intent, retrieve_faq = components
    predict_intent.return_value = {
        "intent": predicted_intent, "score": score, "recommend_fallback": score < 0.30,
    }

    result = chatbot.compose_response(text, faq_topic=predicted_intent)

    assert result["route"] == "clarify"
    assert all(question not in result["message"] for question in chatbot.GUIDED_FAQ_QUESTIONS.values())
    assert result["source_url"] is None
    assert result["support_url"] is None
    assert "faq_id" not in result
    distress_score.assert_called_once_with(text)
    predict_intent.assert_called_once_with(text)
    retrieve_faq.assert_not_called()


def test_unavailable_intent_keeps_support_for_typed_questions(components):
    _, predict_intent, retrieve_faq = components
    predict_intent.return_value = {"intent": None, "score": None, "recommend_fallback": True}

    result = chatbot.compose_response("What payment options are available?")

    assert result["route"] == "advisor"
    assert TEMPLATES["service_unavailable"].message in result["message"]
    assert result["support_url"] == RESOURCES["counselling"].url
    assert result["additional_support_urls"] == (RESOURCES["advisor"].url,)
    assert result["source_url"] is None
    retrieve_faq.assert_not_called()


@pytest.mark.parametrize("selection", [
    {"faq_topic": "made-up-choice"}, {"faq_id": "faq-999"}, {"faq_id": "faq-008"},
    {"faq_id": "faq-009"}, {"faq_id": "faq-012"}, {"faq_id": "faq-013"},
    {"faq_id": "faq-014"}, {"faq_id": "faq-016"}, {"faq_id": "faq-017"},
    {"faq_id": "faq-018"}, {"faq_id": "faq-019"}, {"faq_id": "faq-020"},
    {"faq_id": "faq-022"}, {"faq_id": "faq-023"}, {"faq_id": []},
    {"faq_id": "faq-003", "faq_topic": GUIDED_INTENT},
])
def test_unknown_withheld_or_ambiguous_guided_choice_does_not_call_models(components, selection):
    assert chatbot.compose_response(**selection)["route"] == "clarify"
    for component in components:
        component.assert_not_called()


def test_stable_faq_id_keeps_the_legacy_control_response(components):
    result = chatbot.compose_response(faq_id="faq-003")
    assert result["route"] == "faq"
    assert result["message"] == MATCH["answer"]
    assert result["source_url"] == OFFICIAL_SOURCE
    components[2].assert_called_once_with(GUIDED_QUESTION, GUIDED_INTENT)


def test_typed_text_cannot_force_an_explicit_faq_id(components):
    result = chatbot.compose_response("What is the weather today?", faq_id="faq-003")
    assert result["route"] == "clarify"
    assert GUIDED_QUESTION not in result["message"]
    components[2].assert_not_called()


@pytest.fixture
def typed_timetable(monkeypatch):
    today = date(2026, 12, 14)
    candidate = faq_retrieval.Candidate(
        faq_id="faq-024", intent="timetable_access", question="How do I view my timetable in the Student Portal?",
        status="verified_current", answer="Fictional timetable fixture.", source_url=OFFICIAL_SOURCE,
        verified_on=today, scope_type="general",
        scope=faq_retrieval.ScopeRule(("view my timetable",), ("new student",), ("private transcript",), None, {}),
    )
    def install(**changes):
        local = faq_retrieval.FAQRetriever(
            [replace(candidate, **changes)], faq_retrieval.RetrievalSettings(), lambda: today,
        )
        monkeypatch.setattr(faq_retrieval, "_default_retriever", lambda: local)
    install()
    return install


@pytest.mark.parametrize("text", [
    "how to check timetable", "WHERE can I see my timetable?!", "How do I open my class schedule?",
    "pls show me my TIMTABLE",
])
def test_typed_paraphrases_return_the_reviewed_faq_despite_wrong_low_intent(components, typed_timetable, text):
    components[1].return_value = {"intent": "tuition_payments", "score": 0.21, "recommend_fallback": True}
    result = chatbot.compose_response(text, faq_id="faq-003")
    assert result == {
        "route": "faq", "message": "Fictional timetable fixture.", "faq_id": "faq-024",
        "source_url": OFFICIAL_SOURCE, "support_url": None,
    }
    components[2].assert_not_called()


@pytest.mark.parametrize("changes", [
    {"status": "retired"}, {"status": "historical_unverified"}, {"scope_type": "deferred"},
    {"verified_on": date(2026, 9, 14)}, {"source_url": "https://invalid.example.org/"},
    {"scope": faq_retrieval.ScopeRule(("view my timetable",), (), (), date(2026, 12, 13), {})},
])
def test_typed_match_keeps_verification_scope_and_freshness(components, typed_timetable, changes):
    typed_timetable(**changes)
    assert chatbot.compose_response("how to check timetable")["source_url"] is None


@pytest.mark.parametrize("text", [
    "How do I see my timetable as a new student?",
    "Where can I see my timetable for Winter 2024?",
    "How do I see my timetable in 24–25?",
    "Where can I view my timetable and private transcript?",
    "Where do I see my timetable and how do I pay tuition?",
])
def test_typed_scope_does_not_accept_extra_tasks_or_outdated_periods(components, typed_timetable, text):
    assert chatbot.compose_response(text)["source_url"] is None


def test_typed_faq_requires_a_restored_knowledge_base(monkeypatch, components):
    monkeypatch.setattr(faq_retrieval, "_default_retriever", lambda: None)
    result = chatbot.compose_response("how to check timetable")
    assert TEMPLATES["service_unavailable"].message in result["message"]
    assert result["source_url"] is None


@pytest.mark.parametrize("text", [
    "How can I pay tuition? I am thinking about hurting myself.",
    "I need urgent help.",
])
def test_typed_urgent_signals_take_priority_with_a_negative_distress_score(components, text):
    result = chatbot.compose_response(text)
    assert result["support_url"] == RESOURCES["emergency"].url
    assert result["source_url"] is None
    components[1].assert_not_called()
    components[2].assert_not_called()


def test_wrong_faq_id_is_rejected_even_when_intent_agrees(components):
    components[2].return_value = {**MATCH, "faq_id": "faq-004"}
    result = chatbot.compose_response(faq_id="faq-003")
    assert result["route"] == "advisor"
    assert result["source_url"] is None
    assert MATCH["answer"] not in result["message"]


def test_missing_reviewed_question_fails_closed(monkeypatch, components):
    monkeypatch.setattr(faq_retrieval, "_default_retriever", lambda: None)
    result = chatbot.compose_response(faq_id="faq-001")
    assert result["route"] == "advisor"
    assert TEMPLATES["service_unavailable"].message in result["message"]
    assert result["source_url"] is None
    for component in components:
        component.assert_not_called()


def test_guided_catalog_and_answer_respect_live_freshness(monkeypatch):
    today = date(2026, 12, 14)
    question = "Where can I find the project funding guide?"
    candidate = faq_retrieval.Candidate(
        faq_id="faq-001", intent=GUIDED_INTENT, question=question,
        status="verified_current", answer=MATCH["answer"], source_url=OFFICIAL_SOURCE,
        verified_on=today - timedelta(days=90), scope_type="general",
        scope=faq_retrieval.ScopeRule(("funding guide",), (), (), None, {}),
    )
    local = faq_retrieval.FAQRetriever([candidate], faq_retrieval.RetrievalSettings(), lambda: today)
    monkeypatch.setattr(faq_retrieval, "_default_retriever", lambda: local)
    monkeypatch.setattr(escalation, "_predict_score", lambda _: 0.1)
    monkeypatch.setattr(inference, "predict_intent", lambda _: {
        "intent": GUIDED_INTENT, "score": 0.50, "recommend_fallback": False,
    })

    assert chatbot.available_guided_faqs() == [chatbot.GuidedFAQ("faq-001", GUIDED_INTENT, question)]
    assert chatbot.compose_response(faq_id="faq-001")["source_url"] == OFFICIAL_SOURCE

    today += timedelta(days=1)
    assert chatbot.available_guided_faqs() == []
    stale = chatbot.compose_response(faq_id="faq-001")
    assert stale["route"] == "advisor"
    assert stale["source_url"] is None
    assert MATCH["answer"] not in stale["message"]


@pytest.mark.parametrize("score", [0.50, 0.75])
def test_positive_distress_takes_precedence_over_guided_faq(components, score):
    distress_score, predict_intent, retrieve_faq = components
    distress_score.return_value = score
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)
    assert result["route"] == "advisor"
    assert TEMPLATES["general_distress"].message in result["message"]
    assert "college account" in result["message"]
    assert result["support_url"] == RESOURCES["counselling"].url
    assert result["additional_support_urls"] == (RESOURCES["advisor"].url,)
    assert result["source_url"] is None
    predict_intent.assert_not_called()
    retrieve_faq.assert_not_called()


@pytest.mark.parametrize("score", [0.1, None])
def test_urgent_text_gets_support_with_negative_or_missing_model(components, score):
    distress_score, predict_intent, retrieve_faq = components
    distress_score.return_value = score
    text = "I don't feel safe. " + GUIDED_QUESTION
    result = chatbot.compose_response(text, faq_topic=GUIDED_INTENT)
    assert result["route"] == "advisor"
    assert result["message"].startswith(TEMPLATES["emergency_information"].message)
    assert TEMPLATES["general_distress"].message in result["message"]
    assert result["support_url"] == RESOURCES["emergency"].url
    assert result["additional_support_urls"] == (RESOURCES["counselling"].url, RESOURCES["advisor"].url)
    assert result["source_url"] is None
    assert text not in result["message"]
    predict_intent.assert_not_called()
    retrieve_faq.assert_not_called()


def test_urgent_support_remains_available_if_detector_raises(monkeypatch, components):
    def broken_detector(text):
        raise RuntimeError(text)

    monkeypatch.setattr(chatbot, "detect_distress", broken_detector)
    result = chatbot.compose_response("I don't feel safe.")
    assert result["route"] == "advisor"
    assert result["message"].startswith(TEMPLATES["emergency_information"].message)
    assert result["support_url"] == RESOURCES["emergency"].url
    assert result["additional_support_urls"] == (RESOURCES["counselling"].url, RESOURCES["advisor"].url)
    components[1].assert_not_called()
    components[2].assert_not_called()


@pytest.mark.parametrize(("text", "template"), [
    ("I need someone to listen.", "general_distress"),
    ("Can you explain the payment page?", "service_unavailable"),
])
def test_missing_distress_score_preserves_phrase_result(components, text, template):
    distress_score, predict_intent, retrieve_faq = components
    distress_score.side_effect = FileNotFoundError("private model path")
    result = chatbot.compose_response(text)
    assert result["route"] == "advisor"
    assert TEMPLATES[template].message in result["message"]
    assert "private model path" not in result["message"]
    assert result["support_url"] == RESOURCES["counselling"].url
    assert result["additional_support_urls"] == (RESOURCES["advisor"].url,)
    predict_intent.assert_not_called()
    retrieve_faq.assert_not_called()


@pytest.mark.parametrize("text", [
    "How can I appeal my grade?",
    "Can you review my transcript?",
    "Am I eligible for financial aid?",
    "I need an exception to the attendance policy.",
])
def test_individual_administrative_requests_go_to_advisor(components, text):
    _, predict_intent, retrieve_faq = components
    result = chatbot.compose_response(text)
    assert result["route"] == "advisor"
    assert result["message"] == TEMPLATES["complex_administration"].message
    assert result["support_url"] == RESOURCES["advisor"].url
    predict_intent.assert_not_called()
    retrieve_faq.assert_not_called()


@pytest.mark.parametrize(("intent", "score", "fallback", "route"), [
    (GUIDED_INTENT, 0.29, True, "clarify"),
    ("tuition_payments", 0.85, False, "clarify"),
    (None, None, True, "advisor"),
])
def test_intent_gate_keeps_faq_unavailable(components, intent, score, fallback, route):
    _, predict_intent, retrieve_faq = components
    predict_intent.return_value = {"intent": intent, "score": score, "recommend_fallback": fallback}
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)
    assert result["route"] == route
    assert result["source_url"] is None
    retrieve_faq.assert_not_called()


@pytest.mark.parametrize(("status", "route"), [
    ("low_match", "clarify"),
    ("no_match", "advisor"),
    ("unverified", "advisor"),
])
def test_faq_abstention_suppresses_any_answer_and_source(components, status, route):
    components[2].return_value = {**MATCH, "status": status}
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)
    assert result["route"] == route
    assert result["source_url"] is None
    assert MATCH["answer"] not in result["message"]


@pytest.mark.parametrize(("answer", "source"), [
    (None, OFFICIAL_SOURCE),
    (" ", OFFICIAL_SOURCE),
    (MATCH["answer"], None),
    (MATCH["answer"], "http://www.ontario.ca/page/osap"),
    (MATCH["answer"], "https://www.ontario.ca.invalid/page/osap"),
])
def test_faq_match_requires_an_answer_and_official_https_source(components, answer, source):
    components[2].return_value = {**MATCH, "answer": answer, "source_url": source}
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)
    assert result["route"] == "advisor"
    assert result["source_url"] is None


@pytest.mark.parametrize("component_index", [1, 2])
def test_component_exceptions_offer_support_without_logging(components, component_index, capsys, caplog):
    detail = "private artifact details"
    components[component_index].side_effect = RuntimeError(detail)
    result = chatbot.compose_response(faq_topic=GUIDED_INTENT)
    assert result["route"] == "advisor"
    assert result["source_url"] is None
    assert TEMPLATES["service_unavailable"].message in result["message"]
    assert detail not in result["message"]
    assert not caplog.records
    assert capsys.readouterr() == ("", "")
