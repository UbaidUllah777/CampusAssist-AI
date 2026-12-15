"""Retrieve a reviewed FAQ only when its topic and scope are supported."""

from collections.abc import Callable, Mapping
import csv
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal, TypedDict
from unicodedata import normalize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_preparation import FAQ_FIELDS, LABELS, csv_bytes, digest
from .faq_knowledge_base import CANONICAL_IDS, PROCESSED, REVIEW, VERIFIED, build, read_decisions, unique_keys
from .preprocessing import duplicate_key


SCOPE_RULES = REVIEW.with_name("retrieval_scope.json")
Status = Literal["matched", "low_match", "no_match", "unverified"]
LOCAL_ERRORS = (OSError, ValueError, csv.Error)

_REQUEST_PREFIX = (
    r"(?:please\s+)?(?:how|what|where|when|who|why|can|could|should|will|would|do|does|"
    r"apply|book|cancel|change|check|delete|download|drop|explain|find|get|obtain|pay|print|provide|"
    r"request|reset|see|submit|view|withdraw|(?:tell|give|show|help)\s+me)\b"
)
_REQUEST_START = re.compile("^" + _REQUEST_PREFIX)
_CLAUSE_BREAK = re.compile(
    rf"[?;]|\b(?:and|also|but)\b|(?:[,.!]|\r?\n)\s*(?={_REQUEST_PREFIX})", re.IGNORECASE
)
_PERIOD = re.compile(r"\b(?:(?:autumn|fall|winter|spring|summer) 20[0-9]{2}|20[0-9]{2} 20[0-9]{2})\b")
_YEAR = re.compile(r"\b20[0-9]{2}\b")
_SHORT_TERM = re.compile(
    r"\b(?:(?:autumn|fall|winter|spring|summer)(?: (?:of )?[0-9]{2}|[0-9]{2}(?:[0-9]{2})?)"
    r"|(?:w|f|s|su) ?[0-9]{2}(?:[0-9]{2})?)\b"
)
_SHORT_YEAR_RANGE = re.compile(r"\b[0-9]{2}\s*[-/‐‑‒–—−]\s*[0-9]{2}\b(?!\s*(?:%|percent\b))", re.IGNORECASE)
_RELATIVE_TERM = re.compile(r"\b(?:this|next|last|previous) (?:term|semester|year|autumn|fall|winter|spring|summer)\b")
_PERSONAL_DETERMINATION = re.compile(
    r"\b(?:"
    r"(?:am i|(?:can|could|should|will|would) i be|(?:if|whether) (?:i am|im|i (?:will|would) be|(?:ill|id) be))"
    r" (?:eligible|entitled)"
    r"|(?:do i|(?:can|could|will|would) i|(?:if|whether) i) qualify"
    r"|(?:with|in|given|based on) my (?:circumstances|situation|case)"
    r"|(?:(?:can|could|do|will|would) i|(?:if|whether) (?:i (?:will|would)|ill|id))"
    r" (?:get|receive) (?:osap|(?:a|the|any) refund)"
    r"|how much (?:(?:osap|aid|funding) )?(?:can|could|will|would) i (?:get|receive|be refunded)"
    r")\b"
)
_PRIVATE_REQUESTS = (
    "eligible for me", "based on my",
    "my account balance", "my outstanding balance", "my student id",
    "how much do i owe", "how much did i owe", "my funding amount", "what is my refund amount",
    "when will i get my refund", "when will my refund", "is my refund approved",
    "check my refund status", "is my application approved", "when will my osap",
    "how long will my application take", "can you access", "can you check my",
    "can you confirm my", "confirm my payment", "access my account for me",
    "if i am a", "if i am an", "if i am on", "if im a", "if im an", "if im on",
    "if i dont", "if i do not", "if i live", "if i work", "if i study", "if i have", "if i take",
    "if my", "given my", "i am taking", "im taking", "i am enrolled in", "im enrolled in",
)


class FAQResult(TypedDict):
    status: Status
    faq_id: str | None
    answer: str | None
    score: float | None
    source_url: str | None


@dataclass(frozen=True)
class RetrievalSettings:
    """Provisional review, similarity and ambiguity cutoffs."""

    min_similarity: float = 0.30
    min_margin: float = 0.03
    max_review_age_days: int = 90

    def __post_init__(self) -> None:
        for name in ("min_similarity", "min_margin"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0 < value <= 1:
                raise ValueError(f"{name} must be greater than zero and at most one")
        if type(self.max_review_age_days) is not int or self.max_review_age_days < 0:
            raise ValueError("max_review_age_days must be a nonnegative integer")


@dataclass(frozen=True)
class ScopeRule:
    """Local lexical scopes and project safety windows reviewed against the snapshot."""

    anchors: tuple[str, ...]
    exclusions: tuple[str, ...]
    blocked_topics: tuple[str, ...]
    valid_through: date | None
    periods: Mapping[str, date]

    def __post_init__(self) -> None:
        for field in ("anchors", "exclusions", "blocked_topics"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        object.__setattr__(self, "periods", MappingProxyType(dict(self.periods)))

    def allows(self, query: str, today: date) -> bool:
        return contains_phrase(query, self.anchors) and self.allows_context(query, today)

    def allows_context(self, query: str, today: date) -> bool:
        """Check scope exclusions and dates independently of question matching."""
        if self.valid_through is not None and today > self.valid_through:
            return False
        if _RELATIVE_TERM.search(query) or _SHORT_TERM.search(query):
            return False
        if contains_phrase(query, self.exclusions):
            return False
        periods = _PERIOD.findall(query)
        if _YEAR.search(_PERIOD.sub("", query)):
            return False
        return all(period in self.periods and today <= self.periods[period] for period in periods)


@dataclass(frozen=True)
class Candidate:
    faq_id: str
    intent: str
    question: str
    status: str
    answer: str
    source_url: str
    verified_on: date | None
    scope_type: str
    scope: ScopeRule


def contains_phrase(query: str, phrases: tuple[str, ...]) -> bool:
    """Match normalized whole words or phrases."""
    padded = f" {query} "
    return any(f" {phrase} " in padded for phrase in phrases)


def read_rule_phrases(value: object, *, required: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(phrase, str) for phrase in value):
        raise ValueError("Scope phrases must be a list of strings")
    phrases = tuple(duplicate_key(phrase) for phrase in value)
    if (required and not phrases) or any(not phrase for phrase in phrases):
        raise ValueError("Scope rule requires meaningful phrases")
    return phrases


def read_scope_date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError("A scope date must be an ISO date string")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("A scope date must use YYYY-MM-DD")
    return parsed


def read_scope_rules(path: Path, decisions_hash: str) -> dict[str, ScopeRule]:
    """Load separately reviewed rules bound to the exact decision bytes."""
    document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("decisions_sha256") != decisions_hash
    ):
        raise ValueError("Scope rules must match this verification snapshot")
    rules = document.get("rules")
    if not isinstance(rules, dict) or set(rules) != set(CANONICAL_IDS):
        raise ValueError("Scope rules must cover every canonical FAQ ID")
    result = {}
    for faq_id, rule in rules.items():
        if not isinstance(rule, dict) or set(rule) != {
            "anchors", "exclusions", "blocked_topics", "valid_through", "periods",
        }:
            raise ValueError("Invalid FAQ scope rule")
        through = rule["valid_through"]
        through = read_scope_date(through) if through is not None else None
        if not isinstance(rule["periods"], dict):
            raise ValueError("Scope periods must map reviewed terms to safety cutoffs")
        periods = {}
        for term, end in rule["periods"].items():
            cutoff = read_scope_date(end)
            if not _PERIOD.fullmatch(term) or through is None or cutoff > through:
                raise ValueError("Invalid term scope or inconsistent safety cutoff")
            periods[term] = cutoff
        result[faq_id] = ScopeRule(
            anchors=read_rule_phrases(rule["anchors"], required=True),
            exclusions=read_rule_phrases(rule["exclusions"]),
            blocked_topics=read_rule_phrases(rule["blocked_topics"]),
            valid_through=through,
            periods=periods,
        )
    return result


def usable_query(text: object, intent: object) -> str:
    if not isinstance(text, str) or not isinstance(intent, str) or intent not in LABELS:
        return ""
    return duplicate_key(text)


def abstain(
    status: Literal["low_match", "no_match", "unverified"],
    faq_id: str | None = None,
    score: float | None = None,
) -> FAQResult:
    return {"status": status, "faq_id": faq_id, "answer": None, "score": score, "source_url": None}


class FAQRetriever:
    """One fitted, validated local FAQ index with conservative scope checks."""

    def __init__(
        self, candidates: list[Candidate], settings: RetrievalSettings, clock: Callable[[], date],
    ) -> None:
        self._candidates = tuple(sorted(candidates, key=lambda candidate: candidate.faq_id))
        self._settings = settings
        self._clock = clock
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=False)
        self._vectors = self._vectorizer.fit_transform(
            duplicate_key(candidate.question) for candidate in self._candidates
        )

    @classmethod
    def load(
        cls,
        *,
        seed_path: Path = PROCESSED / "faq_seed.csv",
        kb_path: Path = PROCESSED / "faq_kb.csv",
        review_path: Path = REVIEW,
        scope_path: Path = SCOPE_RULES,
        settings: RetrievalSettings = RetrievalSettings(),
        clock: Callable[[], date] = date.today,
    ) -> "FAQRetriever":
        """Rebuild Phase 1 in memory and verify the served CSV and scope snapshot."""
        decision_bytes = review_path.read_bytes()
        rows, _ = build(seed_path, review_path, today=clock())
        if kb_path.read_bytes() != csv_bytes(rows, FAQ_FIELDS):
            raise ValueError("Reviewed FAQ CSV differs from its verified sources")
        decisions = read_decisions(review_path)
        if review_path.read_bytes() != decision_bytes:
            raise ValueError("Review changed while loading")
        rules = read_scope_rules(scope_path, digest(decision_bytes))
        candidates = [
            Candidate(
                faq_id=row["faq_id"], intent=row["intent"], question=row["question"],
                status=row["verification_status"], answer=row["answer"], source_url=row["source_url"],
                verified_on=read_scope_date(row["verified_on"]) if row["verified_on"] else None,
                scope_type=decisions[row["faq_id"]]["scope_type"], scope=rules[row["faq_id"]],
            )
            for row in rows
        ]
        return cls(candidates, settings, clock)

    def canonical_question(self, faq_id: str) -> str | None:
        """Find the reviewed wording for a guided choice from the validated snapshot."""
        return next((
            candidate.question for candidate in self._candidates
            if candidate.faq_id == faq_id and candidate.status == VERIFIED
            and candidate.scope_type not in {"deferred", "unsupported"}
        ), None)

    def has_blocked_topic(self, query: str) -> bool:
        """Check the reviewed blocked topics across the entire FAQ inventory."""
        return any(contains_phrase(query, candidate.scope.blocked_topics) for candidate in self._candidates)

    def answer_typed_match(self, faq_id: str, text: str) -> FAQResult:
        """Apply the reviewed serving restrictions to an independently matched FAQ ID."""
        candidate = next((item for item in self._candidates if item.faq_id == faq_id), None)
        query = duplicate_key(text)
        if candidate is None or not query or self.has_blocked_topic(query) or self._multiple_topics(text):
            return abstain("no_match")
        return self._answer_candidate(candidate, text, query, score=None, require_anchor=False)

    def _answer_candidate(
        self, candidate: Candidate, text: str, query: str, *, score: float | None, require_anchor: bool,
    ) -> FAQResult:
        today = self._clock()
        age = (today - candidate.verified_on).days if candidate.verified_on else -1
        if (
            candidate.status != VERIFIED or candidate.scope_type in {"deferred", "unsupported"}
            or not 0 <= age <= self._settings.max_review_age_days
            or _PERSONAL_DETERMINATION.search(query)
            or contains_phrase(query, _PRIVATE_REQUESTS)
            or _SHORT_YEAR_RANGE.search(normalize("NFKC", text))
            or not candidate.scope.allows_context(query, today)
            or (require_anchor and not contains_phrase(query, candidate.scope.anchors))
        ):
            return abstain("unverified", candidate.faq_id, score)
        return {
            "status": "matched", "faq_id": candidate.faq_id, "answer": candidate.answer,
            "score": score, "source_url": candidate.source_url,
        }

    def _multiple_topics(self, text: str) -> bool:
        """Defer distinct anchored topics or a separate, unsupported request."""
        clauses = [clause for part in _CLAUSE_BREAK.split(text) if (clause := duplicate_key(part))]
        if len(clauses) < 2:
            return False
        anchored = []
        independent_request = False
        for clause in clauses:
            topics = {
                candidate.faq_id for candidate in self._candidates
                if contains_phrase(clause, candidate.scope.anchors)
            }
            if topics:
                anchored.append(topics)
            elif _REQUEST_START.search(clause):
                independent_request = True
        return bool(anchored) and (independent_request or not set.intersection(*anchored))

    def retrieve(self, text: object, intent: object) -> FAQResult:
        """Rank all canonical questions and serve only one safe, in-intent match."""
        query = usable_query(text, intent)
        if not isinstance(text, str) or not query:
            return abstain("no_match")
        try:
            vector = self._vectorizer.transform([query])
            if vector.nnz == 0:
                return abstain("no_match")
            similarities = cosine_similarity(vector, self._vectors)[0]
        except (OSError, ValueError):
            return abstain("no_match")
        if not all(isfinite(score) for score in similarities):
            return abstain("no_match")
        scores = [max(0.0, min(float(score), 1.0)) for score in similarities]
        ranked = sorted(zip(self._candidates, scores), key=lambda item: (-item[1], item[0].faq_id))
        top, score = ranked[0]
        if score <= 0:
            return abstain("no_match")
        for candidate, similarity in ranked:
            if contains_phrase(query, candidate.scope.blocked_topics):
                return abstain("unverified", candidate.faq_id, similarity)

        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if score < self._settings.min_similarity or score - runner_up < self._settings.min_margin:
            return abstain("low_match", top.faq_id, score)
        if self._multiple_topics(text):
            return abstain("low_match", top.faq_id, score)
        if top.status != VERIFIED or top.scope_type in {"deferred", "unsupported"}:
            return abstain("unverified", top.faq_id, score)
        if top.intent != intent:
            return abstain("low_match", top.faq_id, score)
        return self._answer_candidate(top, text, query, score=score, require_anchor=True)


@lru_cache(maxsize=1)
def _default_retriever() -> FAQRetriever | None:
    try:
        return FAQRetriever.load()
    except LOCAL_ERRORS:
        return None


def reload_faq_retriever() -> bool:
    """Reload the default local artifacts after an approved update or a load failure."""
    _default_retriever.cache_clear()
    return _default_retriever() is not None


def canonical_faq_question(faq_id: str) -> str | None:
    """Return reviewed wording when the original local index is available."""
    retriever = _default_retriever()
    return retriever.canonical_question(faq_id) if retriever is not None else None


def retrieve_faq(text: object, intent: object) -> FAQResult:
    """Return the shared FAQ contract without exposing local file errors."""
    if not usable_query(text, intent):
        return abstain("no_match")
    retriever = _default_retriever()
    return retriever.retrieve(text, intent) if retriever is not None else abstain("no_match")


def answer_typed_match(faq_id: str, text: str) -> FAQResult | None:
    """Return an approved answer or abstention, with None for an unavailable snapshot."""
    retriever = _default_retriever()
    return retriever.answer_typed_match(faq_id, text) if retriever is not None else None
