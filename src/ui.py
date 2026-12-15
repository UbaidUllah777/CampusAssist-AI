"""Render CampusAssist and keep each conversation in its Streamlit session."""

from html import escape
from pathlib import Path
from typing import TypedDict

import streamlit as st

from .chatbot import (
    ChatbotResponse, GuidedFAQ, available_guided_faqs, compose_response, support_response,
)
from .distress_support import RESOURCES, TEMPLATES

_HISTORY_KEY = "campusassist_history"
_INPUT_KEY = "campusassist_input"
_FAQ_CATEGORIES = {
    "financial_aid_awards": "Financial aid and awards",
    "tuition_payments": "Tuition payments",
    "refunds_withdrawals": "Refunds and withdrawals",
    "course_registration": "Course registration",
    "timetable_access": "Timetable access",
    "student_portal_access": "Student portal access",
}
_SUPPORT_LINK_LABELS = {resource.url: resource.purpose for resource in RESOURCES.values()}
_SUPPORT_LINK_LABELS[RESOURCES["emergency"].url] = "Canada emergency and crisis support"


class ChatTurn(TypedDict):
    question: str
    response: ChatbotResponse


def _history() -> list[ChatTurn]:
    return st.session_state.setdefault(_HISTORY_KEY, [])


def _add_turn(question: str, *, faq_id: str | None = None) -> None:
    try:
        response = compose_response(faq_id=faq_id) if faq_id is not None else compose_response(question)
    except Exception:
        # Keep the session usable and the submitted message out of error logs.
        response = support_response(TEMPLATES["service_unavailable"])
    _history().append({"question": question, "response": response})


def _submit_message() -> None:
    question = st.session_state.get(_INPUT_KEY)
    if isinstance(question, str) and question.strip():
        _add_turn(question)


def _submit_guided(faq: GuidedFAQ) -> None:
    _add_turn(faq.question, faq_id=faq.faq_id)


def _clear_chat() -> None:
    st.session_state[_HISTORY_KEY] = []


def _render_emergency_help() -> None:
    """Use a browser-native disclosure that opens during slow or failed routing."""
    message = escape(TEMPLATES["emergency_information"].message)
    support_url = escape(RESOURCES["emergency"].url, quote=True)
    st.html(
        f"""
        <details class="campus-emergency">
          <summary>Emergency help</summary>
          <div class="campus-emergency-panel">
            <h2>Emergency support</h2>
            <p>{message}</p>
            <a href="{support_url}" target="_blank" rel="noopener noreferrer">
              View official support options
            </a>
          </div>
        </details>
        """
    )


def _render_turn(turn: ChatTurn) -> None:
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        response = turn["response"]
        st.text(response["message"])
        if response["route"] == "faq" and response["source_url"]:
            st.link_button("Read the official source", response["source_url"])
        urls = (response["support_url"], *response.get("additional_support_urls", ()))
        for support_url in dict.fromkeys(urls):
            if support_url is not None and support_url in _SUPPORT_LINK_LABELS:
                st.link_button(_SUPPORT_LINK_LABELS[support_url], support_url)


def _render_guided_questions() -> None:
    st.subheader("Guided questions")
    try:
        options = available_guided_faqs()
    except Exception:
        options = []
    if not options:
        st.caption("Guided questions are temporarily unavailable. You can still type a request for help.")
        return

    st.caption("Open a category and choose a question for a verified answer with its official source.")
    for intent, label in _FAQ_CATEGORIES.items():
        questions = [faq for faq in options if faq.intent == intent]
        if questions:
            with st.expander(label):
                for faq in questions:
                    st.button(faq.question, key=faq.button_key, on_click=_submit_guided, args=(faq,), width="stretch")


def render_app() -> None:
    """Render the controls, conversation, and message entry."""
    st.html(Path(__file__).with_name("campusassist.css"))
    _render_emergency_help()
    st.html("""
        <section class="campus-intro" aria-labelledby="campus-title">
          <p class="campus-label">Student affairs</p>
          <h1 id="campus-title">CampusAssist AI</h1>
          <p>Ask a student services question or browse verified answers by topic.</p>
        </section>
    """)

    with st.container(key="campus_guided"):
        _render_guided_questions()

    history = _history()
    with st.container(key="campus_conversation", border=True):
        heading, actions = st.columns([4, 1.4], vertical_alignment="center")
        heading.subheader("Chat")
        if history:
            actions.button("Clear chat", key="clear_campus_chat", on_click=_clear_chat, width="stretch")
        st.caption("Chat history stays in this session.")
        if history:
            for turn in history:
                _render_turn(turn)
        else:
            st.text("Type a question about student services or choose a guided question.")

    st.chat_input("Type a message about student services", key=_INPUT_KEY, on_submit=_submit_message)
