"""Route one user action to a verified FAQ, clarification, or support."""

import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple, NotRequired, TypedDict

from .distress_support import RESOURCES, TEMPLATES, SupportTemplate
from .escalation import detect_distress, get_urgent_support
from .preprocessing import duplicate_key


if TYPE_CHECKING:
    from .faq_retrieval import FAQResult


Route = Literal["faq", "clarify", "advisor", "emergency"]


class ChatbotResponse(TypedDict):
    route: Route
    message: str
    source_url: str | None
    support_url: str | None
    additional_support_urls: NotRequired[tuple[str, ...]]
    faq_id: NotRequired[str]


# Preserve the two released demo prompts and their intent aliases.
GUIDED_FAQ_QUESTIONS = MappingProxyType({
    "financial_aid_awards": "How do I apply for OSAP?",
    "tuition_payments": "How can I pay my tuition and student fees?",
})

_LEGACY_GUIDED_FAQ_IDS = MappingProxyType({
    "financial_aid_awards": "faq-003",
    "tuition_payments": "faq-015",
})
_LEGACY_GUIDED_TOPICS = {faq_id: topic for topic, faq_id in _LEGACY_GUIDED_FAQ_IDS.items()}
_GUIDED_INTENTS = MappingProxyType({
    "faq-003": "financial_aid_awards",
    "faq-001": "financial_aid_awards",
    "faq-002": "financial_aid_awards",
    "faq-004": "financial_aid_awards",
    "faq-005": "financial_aid_awards",
    "faq-006": "financial_aid_awards",
    "faq-007": "financial_aid_awards",
    "faq-010": "financial_aid_awards",
    "faq-011": "financial_aid_awards",
    "faq-015": "tuition_payments",
    "faq-021": "course_registration",
    "faq-024": "timetable_access",
})

_COMPLEX_REQUEST = re.compile(
    r"\b(?:"
    r"(?:appeal|dispute|overturn) my\b|my (?:appeal|academic appeal|grade appeal|grade dispute)\b"
    r"|(?:exception|exemption|waiver) (?:to|from|for)\b"
    r"|(?:review|check|access|change|correct|update|pull up|look up|read|send|retrieve|show me) "
    r"my (?:personal |student |academic )*(?:records?|transcripts?|grades?|account|balance)\b"
    r"|(?:am i|would i be|whether i am|im) (?:personally )?(?:eligible|entitled)\b"
    r"|(?:do i|would i|whether i) qualify\b"
    r"|(?:can|could|will|would) i (?:get|receive) (?:(?:a|this|my|the) refund|osap)\b"
    r"|(?:check|verify|confirm|tell me) (?:if|whether) my (?:refund|payment|application|deposit)\b"
    r"|(?:exactly )?how much (?:im entitled to|will i get back|am i owed|do i owe)\b"
    r"|(?:can|could|will|would) you (?:pay|submit|withdraw|enroll|enrol|apply) (?:my|me|for me|on my behalf)\b"
    r")"
)

# Additional standalone user reports at the app boundary. The versioned
# distress experiment and its original context-aware keyword rules stay intact.
_TYPED_URGENT = re.compile(
    r"(?:^|[.!?;\n]\s*|\band\s+)"
    r"(?:i(?: am|'m)? thinking (?:about|of) (?:hurting|harming) myself\b"
    r"|i need urgent help\b(?=\s*(?:[.!?;\n]|$)))",
    re.IGNORECASE,
)

_ADVISOR_SIGN_IN = "To book a Student Success Advisor, sign in with your college account."


class GuidedFAQ(NamedTuple):
    faq_id: str
    intent: str
    question: str

    @property
    def button_key(self) -> str:
        # Keep the two original widget keys for the published demo and integration checks.
        return "guided_" + _LEGACY_GUIDED_TOPICS.get(self.faq_id, self.faq_id)


def _guided_question(faq_id: str) -> str | None:
    legacy_topic = _LEGACY_GUIDED_TOPICS.get(faq_id)
    if legacy_topic is not None:
        return GUIDED_FAQ_QUESTIONS[legacy_topic]

    from .faq_retrieval import canonical_faq_question

    return canonical_faq_question(faq_id)


def _faq_answer(result: "FAQResult", expected_id: str) -> ChatbotResponse | None:
    from .faq_knowledge_base import official_url

    if result["status"] != "matched" or result["faq_id"] != expected_id:
        return None
    answer, source = result["answer"], result["source_url"]
    if isinstance(answer, str) and answer.strip() and isinstance(source, str) and official_url(source):
        return {
            "route": "faq", "message": answer, "source_url": source, "support_url": None, "faq_id": expected_id,
        }
    return None


def available_guided_faqs() -> list[GuidedFAQ]:
    """List approved prompts that still pass the original retriever's live checks."""
    from .faq_retrieval import retrieve_faq

    options = []
    for faq_id, intent in _GUIDED_INTENTS.items():
        question = _guided_question(faq_id)
        if question and _faq_answer(retrieve_faq(question, intent), faq_id) is not None:
            options.append(GuidedFAQ(faq_id, intent, question))
    return options


def support_response(
    template: SupportTemplate,
    *,
    route: Literal["advisor", "emergency"] = "advisor",
    urgent: SupportTemplate | None = None,
) -> ChatbotResponse:
    """Return the ordered approved support links and the relevant guidance."""
    message = template.message
    if "advisor" in template.resources and template is not TEMPLATES["complex_administration"]:
        message = f"{message} {_ADVISOR_SIGN_IN}"
    if urgent is not None:
        message = f"{urgent.message}\n\n{message}"
    keys = (*urgent.resources, *template.resources) if urgent is not None else template.resources
    urls = tuple(dict.fromkeys(RESOURCES[key].url for key in keys))
    response: ChatbotResponse = {
        "route": route, "message": message, "source_url": None, "support_url": urls[0],
    }
    if len(urls) > 1:
        response["additional_support_urls"] = urls[1:]
    return response


def _clarify() -> ChatbotResponse:
    return {"route": "clarify", "message": "Type a student services question or choose a guided question.",
            "source_url": None, "support_url": None}


_TOPICS = "financial aid and awards, tuition payments, refunds and withdrawals, registration, timetables, and Student Portal access"
_ACADEMIC_TOPIC = re.compile(
    r"\b(?:admission|apply|award|bursar\w*|class|college|course|elective|fee|financial|osap|payment|"
    r"portal|refund|register|registration|schedule|student|timetable|tuition|withdraw\w*)s?\b"
)
_UNCLEAR = re.compile(r"\b(?:account|how much|help|it|this|that|next step|more information)\b")


def _typed_reply(text: str) -> ChatbotResponse:
    from .typed_faq import is_greeting, match_typed_faq

    if is_greeting(text):
        message = f"Hi! I can help with {_TOPICS}. What would you like to know?"
    else:
        result = match_typed_faq(text)
        if result is None:
            return support_response(TEMPLATES["service_unavailable"])
        if result["faq_id"] is not None:
            response = _faq_answer(result, result["faq_id"])
            if response is not None:
                return response
        query = duplicate_key(text)
        if _ACADEMIC_TOPIC.search(query):
            message = ("I couldn’t match that to verified Conestoga information. "
                       "Could you ask about one task at a time, such as viewing a timetable or paying tuition?")
        elif _UNCLEAR.search(query):
            message = f"Could you tell me which student service you mean? I can help with {_TOPICS}."
        else:
            message = f"I can help with Conestoga student services, including {_TOPICS}."
    return {"route": "clarify", "message": message, "source_url": None, "support_url": None}


def compose_response(
    text: object = "",
    *,
    emergency_requested: bool = False,
    faq_id: str | None = None,
    faq_topic: str | None = None,
) -> ChatbotResponse:
    """Offer support first, then answer a guided choice or a verified typed question."""
    if emergency_requested:
        return support_response(TEMPLATES["emergency_information"], route="emergency")
    if not isinstance(text, str):
        return _clarify()

    guided_intent = None
    query = text
    if not text.strip():
        if faq_id is not None and faq_topic is not None:
            return _clarify()
        if isinstance(faq_topic, str):
            faq_id = _LEGACY_GUIDED_FAQ_IDS.get(faq_topic)
        if isinstance(faq_id, str):
            guided_intent = _GUIDED_INTENTS.get(faq_id)
        if guided_intent is not None:
            try:
                query = _guided_question(faq_id)
            except Exception:
                return support_response(TEMPLATES["service_unavailable"])
            if query is None:
                return support_response(TEMPLATES["service_unavailable"])
    if not any(character.isalpha() for character in query):
        return _clarify()

    urgent = get_urgent_support(query)
    if urgent is None and guided_intent is None and _TYPED_URGENT.search(query.replace("’", "'")):
        urgent = TEMPLATES["emergency_information"]
    try:
        distress = detect_distress(query)
    except Exception:
        # Keep urgent information available even if the detector unexpectedly fails.
        return support_response(TEMPLATES["service_unavailable"], urgent=urgent)
    if urgent is not None or distress["keyword_match"] or distress["label"] == 1:
        return support_response(TEMPLATES["general_distress"], urgent=urgent)
    if distress["score"] is None or distress["recommend_escalation"]:
        return support_response(TEMPLATES["service_unavailable"])
    if _COMPLEX_REQUEST.search(duplicate_key(query)):
        return support_response(TEMPLATES["complex_administration"])

    try:
        from .inference import predict_intent

        prediction = predict_intent(query)
    except Exception:
        # A component failure must never expose input text or offer an unverified answer.
        return support_response(TEMPLATES["service_unavailable"])
    predicted_intent = prediction["intent"]
    if predicted_intent is None or prediction["score"] is None:
        return support_response(TEMPLATES["service_unavailable"])
    if guided_intent is None:
        try:
            return _typed_reply(query)
        except Exception:
            return support_response(TEMPLATES["service_unavailable"])
    if prediction["recommend_fallback"] or predicted_intent != guided_intent:
        return _clarify()

    try:
        from .faq_retrieval import retrieve_faq

        result = retrieve_faq(query, guided_intent)
        response = _faq_answer(result, faq_id)
    except Exception:
        return support_response(TEMPLATES["service_unavailable"])
    if response is not None:
        return response
    if result["status"] == "low_match":
        return _clarify()
    return support_response(TEMPLATES["complex_administration"])
