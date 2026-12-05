# FAQ retrieval and response engine

The retrieval engine finds one reviewed FAQ for a known intent and returns its existing answer and official citation when the request fits the reviewed scope. Intent classification identifies the likely topic. Retrieval checks the particular question against all canonical FAQs and decides whether the supplied intent, row status and scope support serving an answer.

## Ranking walkthrough

1. Normalize the student's question with the shared Unicode and punctuation helper. The normalizer keeps alphanumeric terms, including negation words.
2. Transform the normalized question with the fitted TF-IDF vectorizer. Its vocabulary and inverse document weights come from the 24 reviewed canonical questions. Frequent words across those questions receive less weight. The index uses word unigrams and bigrams, scikit-learn's default two-or-more-character token pattern, smoothed inverse document frequency and L2 normalization. Single words provide coverage and adjacent word pairs preserve phrases. There are no English stopword filters, answer text or alias examples in the index.
3. Compute cosine similarity against all 24 question vectors. Cosine compares their direction and yields a similarity score between 0 and 1 here. Shared words and out-of-vocabulary terms can make a high score misleading. The score is not a probability of correctness.
4. Sort by descending similarity and ascending canonical ID. Examine the highest-scoring row and its closest global competitor. A weak score, close competitor, clear second request or conflict with the supplied intent causes abstention. An unverified, retired or deferred top row can block a verified runner-up. A lexical block for a known coverage gap can also stop the response before selecting a verified row.
5. Require an active, currently verified and fresh row, plus a matching scope anchor. Private exclusions, personal-request phrases and term checks can block service. Return the stored reviewed answer and source URL only after these checks.

### Provisional settings

| `RetrievalSettings` field | Default | Purpose |
| --- | ---: | --- |
| `min_similarity` | 0.35 | Minimum cosine score of the global leader. |
| `min_margin` | 0.08 | Minimum score difference between the global leader and runner-up. |
| `max_review_age_days` | 90 | Maximum elapsed calendar days since source verification. |

The configuration is a starting point for development. It is independent of the intent model cutoff. Call `FAQRetriever.load(settings=RetrievalSettings(...))` to try a different configuration on development or validation examples. A date-producing `clock` can be supplied for deterministic tests. Freshness is checked for every query, including for a cached index. Unknown, expired and ambiguous periods cause abstention. Two-digit academic year ranges like `24/25` are detected before slash and hyphen separators are removed. Invoice percentages remain valid. Term cutoffs in the local rules are project safety limits for the reviewed snapshot. Confirm the underlying policy and dates manually before a demonstration or deployment.

## Scope controls

Do not treat the eligibility text as a rule that can decide a particular student's case. The engine uses conservative phrase checks for requests about personal balances, individual eligibility, funding or refunds, private records and other sensitive account actions. Local scope rules require an in-scope topic phrase and exclude known unsupported populations and requests. A comma, sentence break or new line separates clauses when followed by an explicit request. Common conjunctions and question delimiters also expose distinct requests. Clauses with a shared topic can still match. These checks can miss paraphrases and can defer legitimate questions. Similarity and scope review are both required.

- `faq-014` covers payment posting. Receipt, downloadable proof-of-payment and tax-slip requests are explicit blocks.
- `faq-016` can return the reviewed 2026–2027 schedule guidance with its eligibility conditions. Requests for personal approvals, unsupported populations or exact personal dates are deferred.
- `faq-017`, `faq-022` and `faq-012` remain visible to ranking to prevent substitution. The retired balance and unverified held-enrolment rows cannot serve answers. The consent record remains outside active retrieval.
- General OSAP screening, refund forms and conditional registration procedures are limited to their documented scope. Requests about exact amounts, status or individual eligibility need the relevant official service.

## Interface and result semantics

The application entry point is `retrieve_faq(text, intent)` in `src.faq_retrieval`. It accepts a nonblank query with alphanumeric content and an exact active intent label. The result always has `status`, `faq_id`, `answer`, `score` and `source_url`.

| Status | Meaning | ID and score |
| --- | --- | --- |
| `matched` | One fresh, verified, in-intent and in-scope FAQ passed the checks. | Accepted ID and cosine score. The answer and official URL are populated. |
| `low_match` | Weak or ambiguous evidence, distinct requests or a global leader whose intent disagrees with the supplied label. | Global leader's ID and cosine score for diagnostics. |
| `unverified` | An identified topic is blocked by scope, verification state, freshness or an explicit coverage-gap phrase. | Blocked ID and its actual cosine score. A lexical coverage-gap phrase can identify a row that is not the leader or has a zero score. |
| `no_match` | Invalid input, unavailable index, zero lexical overlap or an expected local transformation error. | Both fields are null. |

For all abstentions the answer and source URL are null. A diagnostic ID gives the caller information about the decision and must not be used to fetch an answer by a different path. The engine returns a fresh result for each query and snapshots scope phrases and periods when the rules are loaded. It handles expected local validation errors without exposing exception text. It does not store or log queries.

## Local setup, tests and reloads

Use the approved Phase 1 seed, built `data/processed/faq_kb.csv` and `data/private/faq_verification/decisions.json`. Also obtain `data/private/faq_verification/retrieval_scope.json` through the approved private handover. The scope file uses `schema_version`, `decisions_sha256` and a `rules` object keyed by all canonical IDs. Each rule has:

| Field | Meaning |
| --- | --- |
| `anchors` | At least one whole-word or multiword phrase for the supported topic. |
| `exclusions` | Phrases that limit service for this row. |
| `blocked_topics` | Known gaps that can block the response across all candidates. |
| `valid_through` | Inclusive ISO safety cutoff or null. |
| `periods` | Explicitly supported normalized season/year or academic-year terms and their inclusive safety cutoffs. Use an empty object when explicit periods are unreviewed. |

All detailed source evidence and the scope file stay Git-ignored. The scope file is bound to the exact private decisions bytes by SHA-256. The Phase 1 builder reconstructs the reviewed CSV in memory at load time and the loader compares it byte for byte with the served file. Required artifacts that are missing, inconsistent or invalid prevent initialization. The first valid query loads and fits the index. The process reuses that state across queries. After an approved source update, regenerate and validate the CSV, review the rules against the new decision snapshot and record the new hash. Call `reload_faq_retriever()` or restart the process to load that aligned set. Reload is also how a running process recovers after a cached load failure.

Run the following in PowerShell from the repository root. The sample prints only diagnostic fields for fictional text.

```powershell
.\.venv\Scripts\python.exe -m src.faq_knowledge_base validate
@'
from src.faq_retrieval import retrieve_faq

result = retrieve_faq("How do I pay my tuition fees?", "tuition_payments")
print(result["status"], result["faq_id"], result["score"])
'@ | .\.venv\Scripts\python.exe -

$testTemp = '.pytest_cache/faq-retrieval-' + [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m pytest -q tests/test_faq_retrieval.py --basetemp $testTemp
```

## Review, evaluation and integration

Koushik can inspect the private rows and rules for payment posting, payment schedules, held enrolment and student-record consent. For each case, run one supported or blocked fictional utterance and explain the top candidate, score, margin or scope rule, and whether the response may include an answer and URL. Trace `retrieve_faq` from the input through the cached retriever to the result. Record those reviews after they occur.

In Phase 3, create independent example groups for each active intent and for incorrect intents, cross-topic ambiguity, unsupported scopes and known gaps. Split by scenario or paraphrase group. Choose similarity and margin settings on validation data with attention to incorrect acceptance, then freeze the settings before opening the held-out test split. Report per-intent support, verified-answer precision and coverage, fallback and unsafe acceptance, and representative errors. The current smoke queries are development checks.

Ved owns application routing and integrated DVC. The app can pass an accepted intent prediction into this callable and route abstentions to clarification or human support. Distress and emergency handling remain separate integration responsibilities. The existing DVC graph covers the intent experiment.
