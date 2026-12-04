# Data and inference contracts

The following schemas and interfaces are planned. Ubaid owns the initial FAQ knowledge base and intent dataset. Koushik reviews sources and owns retrieval. Sukhchain owns the separate distress dataset and detector. Ved owns application routing and integration.

## Source provenance

| Source | Coverage | Limitations |
| --- | --- | --- |
| `RO_FAQ_Winter_2024.pdf`, Office of the Registrar, updated December 2023 | Financial services (pp. 1–2), client services and fees (pp. 3–4), records and enrolment (pp. 5–6) | Historical instructions, deadlines, links and contacts. The timetable examples are specific to Winter 2024. |
| `Student_Fees_FAQ_Winter_2024.pdf`, Student Fees, Winter 2024 (filename) | Payments, payment schedules, receipts and balances (p. 1) | Overlaps with the Registrar FAQ. The payment-schedule details differ, so current official guidance must resolve the discrepancy. |

The course-supplied PDFs stay local in `course_materials/`. Keep a local source manifest with filename, source organization, edition or update date where known, page count and SHA-256. For current official sources, also record the title, URL, date checked and any effective term or eligibility scope. Document permission to redistribute each derived artifact before putting it in Git, a DVC remote, a notebook output or the public report. When sharing is restricted, provide local preparation instructions and use authorized synthetic fixtures for public examples. Course protocol examples provide implementation context only.

## Proposed intent taxonomy

| Label | Assign when the requested action concerns |
| --- | --- |
| `financial_aid_awards` | OSAP applications, supporting documents, funding status or deferral, scholarships and bursaries. |
| `tuition_payments` | Fee balances, deposits, paying fees, payment schedules, posting and receipts. |
| `refunds_withdrawals` | Requesting a refund or withdrawing from a program. |
| `course_registration` | Electives, add/drop, block changes or held enrolment. |
| `timetable_access` | Viewing a timetable or diagnosing why it is unavailable. |
| `student_portal_access` | Signing in, unlocking an account, MFA or gaining access to portal forms. |
| `student_records_requests` | Records requests and account-information consent. Treat letters and transcripts as candidates because the source only lists their forms. |

Assign the intent by the user's requested action. Payment for a held course belongs to `course_registration` when the goal is securing the enrolment. A fee balance belongs to `tuition_payments` even when the query mentions a missing timetable. A request asking why a timetable is missing belongs to `timetable_access`. Flag ambiguous and multi-intent examples for review. During Phase 2, audit independent FAQ group counts before freezing labels. Merge or defer sparse categories with a recorded rationale. Treat unsupported queries as a separate routing and evaluation case. The planned classifier has no `out_of_scope` class.

## File and column conventions

Use UTF-8 CSV with named headers, quoted text where needed and one record per row. Paths below are relative to the repository root. Required fields must be present and nonblank. Optional values use an empty field, never a string such as `N/A`. Preserve identifier columns as strings when loading. Assign stable, opaque IDs when records are created and retain them across text edits. Record rejected rows and reasons locally, with no sensitive text in shared logs.

### FAQ knowledge base

**Paths** `data/processed/faq_seed.csv` for Ubaid's historical extraction and `data/processed/faq_kb.csv` for Koushik's reviewed application dataset. Both use the schema below. Retain the canonical FAQ IDs across handoff so source references remain valid.

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `faq_id` | string | Yes | Unique and stable for the canonical FAQ. |
| `question`, `answer` | string | Yes | Nonempty. Keep the source meaning and capture material differences for review. |
| `intent` | enum | Yes | One approved intent label. |
| `source_document` | string | Yes | Primary source filename or official page title. |
| `source_page` | positive integer | For PDFs | One-based PDF page where the entry begins. Track any span or secondary sources in the local manifest. |
| `source_url` | HTTPS URL | For verified entries | Current official verification URL. It may be blank for historical local material. |
| `verification_status` | enum | Yes | `historical_unverified`, `verified_current`, `conflicting` or `retired`. |
| `verified_on` | ISO date | For verified entries | Date checked against the official source. |

Normalize equivalent FAQs across documents to one canonical ID and retain the secondary citations in the manifest. Resolve policy differences before changing a record to `verified_current`. Student-facing retrieval is limited to verified, in-scope answers and returns a fallback for stale, conflicting, missing or weak matches.

### Intent dataset

**Path** `data/processed/intent_dataset.csv`

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `query_id` | string | Yes | Unique within this dataset, with an `intent-` prefix. |
| `text` | string | Yes | One student-style query. Preserve meaningful punctuation and negation. |
| `intent` | enum | Yes | One approved intent label. Resolve any label conflict before training. |
| `source_faq_id` | string | For FAQ-derived rows | Must resolve to the originating canonical FAQ in the seed. Blank for independent examples. |
| `group_id` | string | Yes | The canonical FAQ ID for its examples, or the shared scenario ID for independent examples and their variants. |
| `example_origin` | enum | Yes | `faq_source` (from a supplied question), `team_paraphrase`, `team_authored` or `synthetic` (software-generated). |
| `split` | enum | Yes in published processed data | `train`, `validation` or `test`. |

FAQ-derived paraphrases and synthetic variants carry the source ID and inherit the FAQ group. Team-authored examples are original fictional scenarios. For generated examples, record the tool, version and generation method and review each example for label fidelity and sensitive information. Record origin, collection and redistribution status in the dataset manifest. Document simulated examples in the report and avoid treating their performance as evidence about real student traffic.

### Distress dataset

**Path** `data/processed/distress_dataset.csv`

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `query_id` | string | Yes | Unique within this dataset, with a `distress-` prefix. |
| `text` | string | Yes | One fictitious or authorized de-identified query without personal details. |
| `distress_label` | integer enum | Yes | `1` signals a need to offer support under the annotation guide. `0` means the query lacks that signal under the guide. |
| `example_origin` | enum | Yes | `team_authored`, `team_paraphrase` or `synthetic`. |
| `group_id` | string | Yes | Shared scenario ID for the original, all paraphrases and generated variants. |
| `split` | enum | Yes in published processed data | `train`, `validation` or `test`. |

Sukhchain will document the annotation guide, include routine academic frustration and ambiguous language as review cases, and record disagreements. The label is for support routing. It carries no clinical meaning.

### Validation and split policy

1. Validate headers, types, enums, unique IDs, required text and references. Check that optional fields are blank only where allowed. Quarantine malformed rows or conflicting labels for human review.
2. Compare normalized text using Unicode normalization, case folding and whitespace collapse for duplicate detection. Inspect near-duplicates before splitting, including repeated topics across PDFs and generated phrasing templates. Dedupe indistinguishable rows. Merge group IDs when equivalent questions from different sources or ancestor scenarios share meaning.
3. Assign groups deterministically with seed `42`, aiming for approximately 70% training, 15% validation and 15% test while preserving label representation when feasible. Freeze and version the actual group-to-split mapping. Record seed, input hash, label mapping and group and row counts by class and split. Fail validation on group overlap or identical normalized text across splits.
4. If a class has too few independent groups, collect or author independent examples, consolidate defensible labels or report missing support in a split. Keep group isolation in every case. Audit for shared templates or duplicate text across model splits before any combined end-to-end evaluation.
5. Fit vectorizers and model parameters on training only. Choose hyperparameters and fallback thresholds with validation only. Keep test data held out until evaluation. Report per-class support, class gaps, confusion and failure cases. An end-to-end retrieval demonstration using a populated FAQ knowledge base is a separate evaluation from held-out intent classification.

## Inference interfaces

| Owner and planned call | Input | Return |
| --- | --- | --- |
| Ubaid, `predict_intent(text)` | Nonblank string | `intent: str \| None`, `score: float \| None`, `recommend_fallback: bool`. An in-vocabulary prediction includes its top-class score in `[0, 1]`. Unavailable models return empty values and recommend fallback. |
| Sukhchain, `detect_distress(text)` | Nonblank string | `label: int \| None`, `score: float \| None` (positive-class score), `keyword_match: bool`, `recommend_escalation: bool`. A keyword override can escalate when model scores are unavailable. |
| Koushik, `retrieve_faq(text, intent)` | Nonblank string and an approved intent | `status: matched \| low_match \| no_match \| unverified`, `faq_id: str \| None`, `answer: str \| None`, `score: float \| None`, `source_url: str \| None`. Only `matched` returns an answer and verified source URL. |
| Ved, `compose_response(text, *, emergency_requested=False)` | Student text and an independent UI action | `route: faq \| clarify \| advisor \| emergency`, `message: str`, `source_url: str \| None`, `support_url: str \| None`. The explicit emergency action accepts empty text and must work when models fail to load. |

Scores are model- or retrieval-specific. A top-class score alone cannot establish that a query is in scope. Record validation-selected thresholds in versioned configuration and evaluate clearly out-of-scope and ambiguous queries separately. Route an explicit emergency action first, then keyword or distress escalation, then clarification or advisor fallback for empty, uncertain, unavailable or unsupported cases. Return a verified FAQ only after those checks. Routine complex requests also have an advisor path. Keep chat history in memory for the current session and keep raw messages out of telemetry, persistent storage and automated handoffs. Sukhchain supplies advisor escalation criteria and text. Ved wires the routes and independent emergency control.
