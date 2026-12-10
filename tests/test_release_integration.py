"""Check the Streamlit release with the restored CPU models and approved FAQ."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.distress_support import RESOURCES
from src.faq_knowledge_base import official_url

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
    ("Where can I download my tuition receipt?", ("advisor",)),
    ("Can you review my transcript?", ("advisor",)),
])
def test_typed_release_requests_get_support_without_a_faq_source(question, support_options):
    app = launch_app()
    app.chat_input[0].set_value(question).run()

    assert not app.exception
    assert len(app.chat_message) == 2
    assert "Read the official source" not in visible_links(app)
    assert set(visible_links(app).values()) & {RESOURCES[key].url for key in support_options}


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
