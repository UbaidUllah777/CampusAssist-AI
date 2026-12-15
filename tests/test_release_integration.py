"""Check the Streamlit release with the restored CPU models and approved FAQ."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.chatbot import available_guided_faqs, compose_response
from src.distress_support import RESOURCES
from src.faq_knowledge_base import official_url
from src.faq_retrieval import retrieve_faq
from src.inference import predict_intent

pytestmark = pytest.mark.skipif(
    os.environ.get("CAMPUSASSIST_RELEASE_CHECKS") != "1",
    reason="Set CAMPUSASSIST_RELEASE_CHECKS=1 after verifying the restored artifacts",
)

APP = Path(__file__).resolve().parents[1] / "app.py"


def launch_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=45).run()
    assert not app.exception
    return app


def visible_links(app: AppTest) -> dict[str, str]:
    return {element.proto.label: element.proto.url for element in app.get("link_button")}


@pytest.mark.parametrize(("topic", "source"), [
    ("financial_aid_awards", "https://www.ontario.ca/page/how-apply-osap"),
    ("tuition_payments", "https://www.conestogac.on.ca/admissions/paying-your-fees/payments-invoicing"),
])
def test_guided_release_answer_has_approved_source(topic, source):
    app = launch_app()
    app.button(key=f"guided_{topic}").click().run()

    assert not app.exception
    assert len(app.chat_message) == 2
    assert visible_links(app)["Read the official source"] == source
    assert official_url(source)


@pytest.mark.parametrize(("question", "support_options"), [
    ("I need help with my next step.", ("advisor", "counselling")),
    ("Can you review my transcript?", ("advisor",)),
])
def test_typed_release_requests_get_support_without_a_faq_source(question, support_options):
    app = launch_app()
    app.chat_input[0].set_value(question).run()

    assert not app.exception
    assert len(app.chat_message) == 2
    assert "Read the official source" not in visible_links(app)
    assert set(visible_links(app).values()) & {RESOURCES[key].url for key in support_options}


def test_restored_typed_replies_do_not_suggest_an_unverified_topic():
    app = launch_app()
    questions = (
        "how to apply for admission", "Hello", "Where can I download my tuition receipt?",
        "I want a refund", "i want Refunds and Tuition payments", "What is the weather today?",
    )

    for turn, question in enumerate(questions, start=1):
        app.chat_input[0].set_value(question).run()
        assert not app.exception, question
        assert len(app.chat_message) == 2 * turn, question
        reply = app.chat_message[-1].text[0].value
        assert reply == compose_response(question)["message"], question

    assert not visible_links(app)


@pytest.mark.parametrize(("question", "faq_id"), [
    ("how to check timetable", "faq-024"),
    ("Where can I see my timetable?", "faq-024"),
    ("What payment methods does the college accept?", "faq-015"),
    ("Can part-time students apply for OSAP?", "faq-002"),
    ("How do I request a refund?", "faq-018"),
    ("How can I change my academic block?", "faq-021"),
    ("How do I sign in to the Student Portal?", "faq-013"),
])
def test_real_typed_question_shows_verified_answer_and_link(question, faq_id):
    response = compose_response(question)
    assert response["route"] == "faq" and response["faq_id"] == faq_id
    assert official_url(response["source_url"])

    app = launch_app()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    assert app.chat_message[-1].text[0].value == response["message"]
    assert visible_links(app) == {"Read the official source": response["source_url"]}


@pytest.mark.parametrize(("faq_id", "intent"), [
    ("faq-001", "financial_aid_awards"), ("faq-002", "financial_aid_awards"),
    ("faq-003", "financial_aid_awards"), ("faq-004", "financial_aid_awards"),
    ("faq-005", "financial_aid_awards"), ("faq-006", "financial_aid_awards"),
    ("faq-007", "financial_aid_awards"), ("faq-010", "financial_aid_awards"),
    ("faq-011", "financial_aid_awards"), ("faq-015", "tuition_payments"),
    ("faq-021", "course_registration"), ("faq-024", "timetable_access"),
])
def test_restored_guided_id_answers_its_own_verified_question(faq_id, intent):
    faq = next(q for q in available_guided_faqs() if q.faq_id == faq_id)
    assert faq.intent == intent
    prediction = predict_intent(faq.question)
    assert prediction["intent"] == intent and not prediction["recommend_fallback"]

    matched = retrieve_faq(faq.question, intent)
    assert matched["status"] == "matched" and matched["faq_id"] == faq_id
    assert matched["answer"] and official_url(matched["source_url"])

    app = launch_app()
    app.button(key=faq.button_key).click().run()

    assert not app.exception
    assert len(app.chat_message) == 2
    assert app.chat_message[-1].text[0].value == matched["answer"]
    assert visible_links(app) == {"Read the official source": matched["source_url"]}


def test_fictional_distress_request_offers_support():
    app = launch_app()
    app.chat_input[0].set_value("I need someone to listen.").run()

    assert not app.exception
    assert len(app.chat_message) == 2
    assert list(visible_links(app).items()) == [
        (RESOURCES[key].purpose, RESOURCES[key].url) for key in ("counselling", "advisor")
    ]
    assert visible_links(app)[RESOURCES["advisor"].purpose] == "https://successportal.conestogac.on.ca/"
    assert any("sign in with your college account" in item.value for item in app.text)


def test_release_sessions_are_separate_and_clear_preserves_emergency():
    first = launch_app()
    second = launch_app()

    first.button(key="guided_financial_aid_awards").click().run()
    second.button(key="guided_tuition_payments").click().run()
    assert len(first.chat_message) == len(second.chat_message) == 2
    assert visible_links(first)["Read the official source"] != visible_links(second)["Read the official source"]

    first.button(key="clear_campus_chat").click().run()
    assert not first.exception and not second.exception
    assert not first.chat_message and not visible_links(first)
    assert len(second.chat_message) == 2
    emergency = [item.proto.body for item in first.get("html") if "<summary>Emergency help</summary>" in item.proto.body]
    assert len(emergency) == 1 and RESOURCES["emergency"].url in emergency[0]
