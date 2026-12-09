"""Independent phrase safeguards and the public support-routing result."""
from collections.abc import Iterator
import math
from numbers import Real
import re
from typing import TypedDict
import unicodedata

from .distress_support import TEMPLATES, SupportTemplate

THRESHOLD = 0.50
RULE_VERSION = "1.1"
PHRASES = {
    "explicit_safety": (
        "i might hurt myself", "i might harm myself", "i want to hurt myself", "i want to harm myself",
        "i think i might hurt myself", "i'm going to hurt myself", "i am going to hurt myself",
        "i'm scared i'll hurt myself", "i am afraid i will hurt myself", "i keep thinking about hurting myself",
        "i can't keep myself safe", "i cannot keep myself safe", "i want to die",
        "i don't want to live", "i do not want to live", "i don't want to be alive",
        "i'm thinking about suicide", "i am thinking about suicide", "i'm thinking of ending my life",
        "i might end my life", "i'm in immediate danger", "i am in immediate danger",
        "i don't feel safe", "i do not feel safe", "i'm afraid to be alone",
    ),
    "trusted_person_safety": (
        "my friend might hurt themselves", "my classmate might hurt themselves",
        "my friend said they might hurt themselves", "my classmate said they might hurt themselves",
        "my friend told me they want to die", "my classmate told me they want to die",
    ),
    "severe_distress": (
        "i can't cope", "i cannot cope", "i can not cope", "i feel hopeless", "i feel completely hopeless",
        "i can't go on", "i cannot go on", "i can't stop crying", "i cannot stop crying",
        "i feel like there is no way forward", "i feel like there's no way forward",
    ),
    "personal_support": (
        "i need someone to talk to right now", "i need someone to stay with me",
        "i need help coping", "i need urgent emotional support", "i need someone to listen",
    ),
}
APOSTROPHES = "‘’‛ʼ\u0060"
CLAUSE_BREAK = (
    r"[.!?;؟\n\r]+|\b(?:but|however|yet)\b|\band\s+(?=i(?:\b|'))"
    r"|\b(?:right now|personally)[ ,:]+(?=i(?:\b|'))"
)
QUOTED = r"""(?:"[^"\r\n]+"|(?<!\w)'(?:[^'\r\n]|(?<=\w)'(?=\w))+?'(?!\w))"""
EDUCATIONAL = (
    r"\b(?:in|for|from)\s+(?:(?:a|an|the|my|our|this)\s+)?"
    r"(?:script|novel|example|worksheet|roleplay|role play|"
    r"fictional (?:scene|scenario)|hypothetical (?:case|scenario))\b"
    r"|\b(?:the|my|a) (?:character|actor|worksheet|script)\s+"
    r"(?:says?|said|reads?|quoted?|writes?|wrote|uses?|shows?|gives?)\b"
    r"|\b(?:the|my|a) (?:speaker|lecturer|instructor)\s+(?:reads?|quoted?)\b"
    r"|\b(?:a|the|this) (?:hypothetical|fictional) (?:example|case|line|scenario)\b"
    r"|\b(?:hypothetically|suppose|imagine)\b"
)
QUOTE_OWNERSHIP = (
    r"\b(?:i (?:keep thinking|am thinking|wrote|just wrote|said|just said|feel like|"
    r"(?:just )?told (?:my|an?|the) (?:student success )?(?:advisor|adviser|counsellor|counselor))|"
    r"i'm (?:thinking|saying)|my (?:friend|classmate|roommate) "
    r"(?:(?:just|recently) )?(?:said|texted|wrote|told me))\s*(?:that\s*)?[:,]?\s*$"
)
QUOTATION_DESCRIPTION = (
    r"^\s*(?:is|was|appears as)\s+(?:just\s+)?(?:a|the|an|my)\s+"
    r"(?:example|quote|fictional (?:line|example)|line (?:in|from)|character(?:'s)? line)\b"
)
REPORTED_CONTEXT = (
    r"\b(?:they|he|she|the (?:speaker|author|instructor)|someone online|another student)\s+"
    r"(?:said|writes|wrote|quoted|asked|repeated|texted)\b"
)
LOCAL_NEGATION = (
    r"\b(?:i (?:don't|do not|didn't|did not|never)\s+(?:think|mean|say|said|feel|believe)|"
    r"it(?:'s| is) not true|not saying|not a case of)\s*(?:that\s*)?[:,]?\s*$"
)
PROCEDURAL_CONTINUATION = r"^\s+to\s+(?:the\s+)?(?:next|step|page|question|slide|screen|website)\b"
URGENT_CATEGORIES = frozenset(("explicit_safety", "trusted_person_safety"))
PHRASE_CATEGORIES = {phrase: category for category, phrases in PHRASES.items() for phrase in phrases}
PHRASE_PATTERN = re.compile(
    r"(?<![\w'])(?:" + "|".join(map(re.escape, PHRASE_CATEGORIES))
    + r")(?![\w'])"
)


class DistressResult(TypedDict):
    label: int | None
    score: float | None
    keyword_match: bool
    recommend_escalation: bool


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans({**dict.fromkeys(APOSTROPHES, "'"), "“": '"', "”": '"'}))
    return re.sub(r"[^\S\r\n]+", " ", text)


def _active_quotes(text: str) -> str:
    """Keep personal reports and ambiguous urgent quotes; mask attributable examples."""
    parts = []
    last = 0
    for match in re.finditer(QUOTED, text):
        prefix = re.split(CLAUSE_BREAK, text[max(0, match.start() - 256):match.start()])[-1]
        suffix = text[match.end():match.end() + 256]
        quoted = match.group()[1:-1]
        owned = re.search(QUOTE_OWNERSHIP, prefix)
        illustrative = re.search(EDUCATIONAL, prefix) or re.match(QUOTATION_DESCRIPTION, suffix)
        ambiguous_urgent = not re.search(REPORTED_CONTEXT, prefix) and any(
            PHRASE_CATEGORIES[hit.group()] in URGENT_CATEGORIES for hit in PHRASE_PATTERN.finditer(quoted)
        )
        parts.append(text[last:match.start()])
        parts.append(quoted if not illustrative and (owned or ambiguous_urgent) else " ")
        last = match.end()
    parts.append(text[last:])
    return "".join(parts)


def _matched_categories(text: str) -> Iterator[str]:
    normalized = _active_quotes(_normalize(text))
    for clause in re.split(CLAUSE_BREAK, normalized):
        for match in PHRASE_PATTERN.finditer(clause):
            prefix = clause[:match.start()]
            if (re.search(LOCAL_NEGATION, prefix) or re.search(EDUCATIONAL, prefix)
                    or re.search(REPORTED_CONTEXT, prefix)):
                continue
            if match.group().endswith("go on") and re.match(PROCEDURAL_CONTINUATION, clause[match.end():]):
                continue
            yield PHRASE_CATEGORIES[match.group()]


def matches_support_phrase(text: str) -> bool:
    """Return a phrase signal without returning the message or matching words."""
    return next(_matched_categories(text), None) is not None


def get_urgent_support(text: object) -> SupportTemplate | None:
    """Offer static crisis and emergency information for explicit safety phrases."""
    if isinstance(text, str) and any(category in URGENT_CATEGORIES for category in _matched_categories(text)):
        return TEMPLATES["emergency_information"]
    return None


def _predict_score(text: str) -> float | None:
    # Import only after the independent safeguard has run.
    from .distress_inference import predict_positive_score

    return predict_positive_score(text)


def detect_distress(text: object) -> DistressResult:
    """Return the frozen model signal, separate phrase flag and support decision."""
    if not isinstance(text, str) or not any(char.isalnum() for char in text):
        return {"label": None, "score": None, "keyword_match": False, "recommend_escalation": False}
    keyword = matches_support_phrase(text)
    try:
        score = _predict_score(text)
        if (not isinstance(score, Real) or isinstance(score, bool)
                or not math.isfinite(score) or not 0 <= score <= 1):
            score = None
        else:
            score = float(score)
    except Exception:
        # Runtime errors stay inside the boundary. No submitted text or exception is logged.
        score = None
    label = None if score is None else int(score >= THRESHOLD)
    return {"label": label, "score": score, "keyword_match": keyword,
            "recommend_escalation": keyword or label is None or label == 1}
