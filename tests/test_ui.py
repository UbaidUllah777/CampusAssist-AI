"""Verify the Streamlit interface without requiring local model artifacts."""

from pathlib import Path
import tomllib
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from src import ui
from src.chatbot import GUIDED_FAQ_QUESTIONS, GuidedFAQ
from src.distress_support import RESOURCES, TEMPLATES

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SOURCE = "https://www.ontario.ca/page/osap"


def app() -> AppTest:
    return AppTest.from_file(ROOT / "app.py").run()


def link_urls(at: AppTest) -> list[str]:
    return [link.proto.url for link in at.get("link_button")]


def assert_emergency_available(at: AppTest) -> None:
    markup = next(element.proto.body for element in at.get("html") if "campus-emergency" in element.proto.body)
    assert "<summary>Emergency help</summary>" in markup
    assert TEMPLATES["emergency_information"].message in markup
    assert f'href="{RESOURCES["emergency"].url}"' in markup
    assert 'rel="noopener noreferrer"' in markup


@pytest.fixture(autouse=True)
def reviewed_options(monkeypatch):
    options = [
        GuidedFAQ("faq-003", "financial_aid_awards", GUIDED_FAQ_QUESTIONS["financial_aid_awards"]),
        GuidedFAQ("faq-001", "financial_aid_awards", "Where can I find the general funding guide?"),
        GuidedFAQ("faq-015", "tuition_payments", GUIDED_FAQ_QUESTIONS["tuition_payments"]),
    ]
    monkeypatch.setattr(ui, "available_guided_faqs", lambda: options)
    return options


@pytest.mark.parametrize(("topic", "faq_id"), [
    ("financial_aid_awards", "faq-003"), ("faq-001", "faq-001"),
    ("tuition_payments", "faq-015"),
])
def test_guided_button_submits_a_stable_id_and_displays_its_source(monkeypatch, reviewed_options, topic, faq_id):
    router = Mock(return_value={
        "route": "faq", "message": "A verified FAQ response.", "source_url": OFFICIAL_SOURCE, "support_url": None,
    })
    monkeypatch.setattr(ui, "compose_response", router)
    at = app()
    assert_emergency_available(at)
    assert not at.chat_message
    router.assert_not_called()

    at.button(key=f"guided_{topic}").click().run()

    router.assert_called_once_with(faq_id=faq_id)
    assert [message.name for message in at.chat_message] == ["user", "assistant"]
    assert at.chat_message[0].text[0].value == next(q.question for q in reviewed_options if q.faq_id == faq_id)
    assert at.chat_message[1].text[0].value == "A verified FAQ response."
    assert link_urls(at) == [OFFICIAL_SOURCE]
    assert not at.exception


def test_only_populated_guided_categories_appear():
    at = app()
    assert [group.label for group in at.expander] == ["Financial aid and awards", "Tuition payments"]
    assert len(at.expander[0].button) == 2
    assert len(at.expander[1].button) == 1


def test_guided_catalog_unavailable_preserves_chat_and_emergency(monkeypatch):
    monkeypatch.setattr(ui, "available_guided_faqs", lambda: [])
    at = app()
    assert not at.expander
    assert at.chat_input
    assert_emergency_available(at)


def test_typed_messages_are_plain_text_and_appear_once_across_reruns(monkeypatch):
    router = Mock(return_value={
        "route": "clarify",
        "message": "Choose a guided question.",
        "source_url": None,
        "support_url": RESOURCES["advisor"].url,
    })
    monkeypatch.setattr(ui, "compose_response", router)
    at = app()
    question = "<b>Where is the form?</b> [link](https://example.invalid)"

    at.chat_input[0].set_value(question).run()
    at.run()

    router.assert_called_once_with(question)
    assert len(at.chat_message) == 2
    assert at.chat_message[0].text[0].value == question
    assert at.chat_message[1].text[0].value == "Choose a guided question."
    assert link_urls(at) == [RESOURCES["advisor"].url]
    assert not at.exception


def test_clear_removes_only_the_current_sessions_history(monkeypatch):
    router = Mock(return_value={
        "route": "clarify", "message": "Choose a guided question.", "source_url": None, "support_url": None,
    })
    monkeypatch.setattr(ui, "compose_response", router)
    first = app()
    second = app()
    first.chat_input[0].set_value("A question in session one").run()
    second.chat_input[0].set_value("A question in session two").run()

    first.button(key="clear_campus_chat").click().run()

    assert not first.chat_message
    assert_emergency_available(first)
    assert len(second.chat_message) == 2
    assert second.chat_message[0].text[0].value == "A question in session two"
    assert not first.exception and not second.exception


def test_router_failure_keeps_emergency_available_and_offers_advisor(monkeypatch):
    router = Mock(side_effect=RuntimeError("private failure details"))
    monkeypatch.setattr(ui, "compose_response", router)
    at = app()
    assert_emergency_available(at)
    router.assert_not_called()

    at.chat_input[0].set_value("Can you help me?").run()

    assert_emergency_available(at)
    assert not at.exception
    response = at.chat_message[1].text[0].value
    assert response.startswith(TEMPLATES["service_unavailable"].message)
    assert "sign in with your college account" in response
    assert "private failure details" not in response
    assert link_urls(at) == [RESOURCES["counselling"].url, RESOURCES["advisor"].url]


def test_project_configuration_is_local_and_disables_streamlit_telemetry():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["address"] == "127.0.0.1"
    assert config["browser"]["gatherUsageStats"] is False
