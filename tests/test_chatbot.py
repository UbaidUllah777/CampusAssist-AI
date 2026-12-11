"""Verify the routing contract using fictional inputs and component stubs."""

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
    }
    distress_score.assert_called_once_with(GUIDED_QUESTION)
    predict_intent.assert_called_once_with(GUIDED_QUESTION)
    retrieve_faq.assert_called_once_with(GUIDED_QUESTION, GUIDED_INTENT)


def test_typing_a_guided_question_prompts_for_the_explicit_choice(components):
    _, _, retrieve_faq = components
    for topic in (None, GUIDED_INTENT):
        result = chatbot.compose_response(GUIDED_QUESTION, faq_topic=topic)
        assert result["route"] == "clarify"
        assert GUIDED_QUESTION in result["message"]
        assert result["source_url"] is None
        assert result["support_url"] == RESOURCES["advisor"].url
    retrieve_faq.assert_not_called()


def test_unknown_guided_choice_does_not_call_models(components):
    assert chatbot.compose_response(faq_topic="made-up-choice")["route"] == "clarify"
    for component in components:
        component.assert_not_called()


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
