"""Retrieve from a canonical FAQ index extended with reviewed aliases."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import re
from unicodedata import normalize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_preparation import LABELS, ROOT, digest
from .faq_knowledge_base import PROCESSED, REVIEW, VERIFIED, unique_keys
from .faq_retrieval import (
    LOCAL_ERRORS, SCOPE_RULES, Candidate, FAQResult, FAQRetriever, RetrievalSettings,
    _PERSONAL_DETERMINATION, _PRIVATE_REQUESTS, _SHORT_YEAR_RANGE,
    abstain, contains_phrase, usable_query,
)
from .preprocessing import duplicate_key

ALIASES = REVIEW.parent / "phase3b" / "aliases.json"
FREEZE = ROOT / "reports" / "metrics" / "faq_v2_experiment_freeze.json"
VARIANTS = ("global", "intent_aware")
CROSS_INTENT_LIMIT = 0.025
_SECOND_REQUEST = re.compile(r"\b(?:and then|then|as well as|in addition)\b", re.IGNORECASE)


@dataclass(frozen=True)
class V2Configuration:
    variant: str
    min_similarity: float
    min_margin: float
    max_review_age_days: int = 90

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError("Unknown FAQ V2 ranking variant")
        self.settings

    @property
    def settings(self) -> RetrievalSettings:
        return RetrievalSettings(self.min_similarity, self.min_margin, self.max_review_age_days)


@dataclass(frozen=True)
class Alias:
    faq_id: str
    question: str
    origin: str
    rationale: str
    scope: str
    anchor: str


def answerable(candidate: Candidate) -> bool:
    return (
        candidate.status == VERIFIED
        and candidate.scope_type not in {"deferred", "unsupported"}
        and candidate.intent in LABELS
    )


def load_aliases(
    payload: bytes, candidates: Sequence[Candidate], snapshot: Mapping[str, str],
) -> tuple[Alias, ...]:
    """Check canonical binding, provenance, uniqueness and additive scope anchors."""
    document = json.loads(payload, object_pairs_hook=unique_keys)
    if (
        not isinstance(document, dict)
        or set(document) != {"schema_version", "snapshot_sha256", "aliases"}
        or type(document["schema_version"]) is not int
        or document["schema_version"] != 1
        or document["snapshot_sha256"] != snapshot
        or not isinstance(document["aliases"], list)
        or not document["aliases"]
    ):
        raise ValueError("Alias inventory does not match the FAQ snapshot")
    by_id = {candidate.faq_id: candidate for candidate in candidates}
    seen = {duplicate_key(candidate.question) for candidate in candidates}
    counts = defaultdict(int)
    aliases = []
    for row in document["aliases"]:
        fields = {"faq_id", "question", "origin", "rationale", "scope", "anchor"}
        if not isinstance(row, dict) or row.keys() != fields or any(type(v) is not str for v in row.values()):
            raise ValueError("Invalid FAQ alias metadata")
        alias = Alias(**row)
        question = duplicate_key(alias.question)
        anchor = duplicate_key(alias.anchor)
        candidate = by_id.get(alias.faq_id)
        if (
            candidate is None or not answerable(candidate)
            or alias.origin != "ai_authored_from_reviewed_scope" or not alias.rationale.strip()
            or alias.scope != candidate.scope_type or not question or question in seen
            or (alias.anchor and (len(anchor.split()) < 2 or not contains_phrase(question, (anchor,))))
        ):
            raise ValueError("Invalid, out-of-scope or duplicate FAQ alias")
        seen.add(question)
        counts[alias.faq_id] += 1
        if counts[alias.faq_id] > 5:
            raise ValueError("More than five aliases for one FAQ")
        aliases.append(replace(alias, anchor=anchor))
    return tuple(sorted(aliases, key=lambda item: (item.faq_id, duplicate_key(item.question))))


def rank_distinct(faq_ids: Sequence[str], similarities: Sequence[float]) -> list[tuple[str, float]]:
    """Keep the highest similarity per FAQ. Break ties by canonical ID."""
    maximum: dict[str, float] = {}
    for faq_id, similarity in zip(faq_ids, similarities, strict=True):
        if not isfinite(similarity):
            raise ValueError("Nonfinite FAQ similarity")
        score = min(max(float(similarity), 0.0), 1.0)
        maximum[faq_id] = max(score, maximum.get(faq_id, 0.0))
    return sorted(maximum.items(), key=lambda item: (-item[1], item[0]))


class FAQRetrieverV2(FAQRetriever):
    """Expanded index with the baseline loader and multi-request detection."""

    def __init__(
        self, candidates: Sequence[Candidate], aliases: Sequence[Alias],
        configuration: V2Configuration, clock: Callable[[], date],
    ) -> None:
        anchors = defaultdict(list)
        for alias in aliases:
            if alias.anchor:
                anchors[alias.faq_id].append(alias.anchor)
        self._candidates = tuple(
            replace(item, scope=replace(item.scope, anchors=(*item.scope.anchors, *anchors[item.faq_id])))
            for item in sorted(candidates, key=lambda candidate: candidate.faq_id)
        )
        self._by_id = {item.faq_id: item for item in self._candidates}
        self._configuration = configuration
        self._settings = configuration.settings
        self._clock = clock
        entries = [(c.faq_id, duplicate_key(c.question)) for c in self._candidates]
        entries.extend((a.faq_id, duplicate_key(a.question)) for a in aliases)
        entries.sort()
        self._faq_ids = tuple(key for key, _ in entries)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=False)
        self._vectors = self._vectorizer.fit_transform(question for _, question in entries)

    @classmethod
    def load(  # type: ignore[override]
        cls, *, configuration: V2Configuration, seed_path: Path = PROCESSED / "faq_seed.csv",
        kb_path: Path = PROCESSED / "faq_kb.csv", review_path: Path = REVIEW,
        scope_path: Path = SCOPE_RULES, aliases_path: Path = ALIASES,
        clock: Callable[[], date] = date.today, aliases_sha256: str | None = None,
    ) -> "FAQRetrieverV2":
        """Validate the original KB and scope, then bind aliases to the same snapshot."""
        paths = {"kb": kb_path, "decisions": review_path, "scope": scope_path}
        snapshot = {name: digest(path.read_bytes()) for name, path in paths.items()}
        baseline = FAQRetriever.load(
            seed_path=seed_path, kb_path=kb_path, review_path=review_path,
            scope_path=scope_path, clock=clock,
        )
        if snapshot != {name: digest(path.read_bytes()) for name, path in paths.items()}:
            raise ValueError("FAQ snapshot changed while loading")
        payload = aliases_path.read_bytes()
        if aliases_sha256 is not None and digest(payload) != aliases_sha256:
            raise ValueError("FAQ aliases differ from the frozen inventory")
        aliases = load_aliases(payload, baseline._candidates, snapshot)
        return cls(baseline._candidates, aliases, configuration, clock)

    def _rank(self, query: str) -> list[tuple[str, float]]:
        vector = self._vectorizer.transform([query])
        if vector.nnz == 0:
            return []
        return rank_distinct(self._faq_ids, cosine_similarity(vector, self._vectors)[0])

    def retrieve(self, text: object, intent: object) -> FAQResult:
        """Return an answer only after ranking and the scope and safety checks."""
        query = usable_query(text, intent)
        if not isinstance(text, str) or not query:
            return abstain("no_match")
        try:
            ranked = self._rank(query)
        except (OSError, ValueError):
            return abstain("no_match")
        if not ranked or ranked[0][1] <= 0:
            return abstain("no_match")
        for faq_id, score in ranked:
            if contains_phrase(query, self._by_id[faq_id].scope.blocked_topics):
                return abstain("unverified", faq_id, score)

        leader_id, leader_score = ranked[0]
        leader = self._by_id[leader_id]
        if not answerable(leader):
            return abstain("unverified", leader_id, leader_score)
        if self._configuration.variant == "intent_aware":
            compatible = [item for item in ranked if self._by_id[item[0]].intent == intent]
            if not compatible or (leader.intent != intent and (
                leader_score - compatible[0][1] >= CROSS_INTENT_LIMIT
                or contains_phrase(query, leader.scope.anchors)
            )):
                return abstain("low_match", leader_id, leader_score)
            # Unservable candidates still compete across intent boundaries.
            ranked = [item for item in ranked if self._by_id[item[0]].intent == intent
                      or not answerable(self._by_id[item[0]])]

        faq_id, score = ranked[0]
        top = self._by_id[faq_id]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if (
            score < self._settings.min_similarity or score - runner_up < self._settings.min_margin
            or top.intent != intent or self._multiple_topics(_SECOND_REQUEST.sub(" and ", text))
        ):
            return abstain("low_match", faq_id, score)
        today = self._clock()
        age = (today - top.verified_on).days if top.verified_on else -1
        if (
            not answerable(top) or not 0 <= age <= self._settings.max_review_age_days
            or _PERSONAL_DETERMINATION.search(query) or contains_phrase(query, _PRIVATE_REQUESTS)
            or _SHORT_YEAR_RANGE.search(normalize("NFKC", text)) or not top.scope.allows(query, today)
        ):
            return abstain("unverified", faq_id, score)
        return {
            "status": "matched", "faq_id": faq_id, "answer": top.answer,
            "score": score, "source_url": top.source_url,
        }


@lru_cache(maxsize=1)
def _default_retriever() -> FAQRetrieverV2 | None:
    try:
        document = json.loads(FREEZE.read_bytes(), object_pairs_hook=unique_keys)
        checksum = document["input_sha256"]["aliases"]
        if document["schema_version"] != 1 or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid FAQ V2 configuration freeze")
        return FAQRetrieverV2.load(
            configuration=V2Configuration(**document["selected"]), aliases_sha256=checksum,
        )
    except (*LOCAL_ERRORS, KeyError, TypeError):
        return None


def retrieve_faq(text: object, intent: object) -> FAQResult:
    """Return the frozen V2 decision or a safe abstention on local load failure."""
    if not usable_query(text, intent):
        return abstain("no_match")
    retriever = _default_retriever()
    return retriever.retrieve(text, intent) if retriever is not None else abstain("no_match")
