# Phase 2 dataset preparation

The released artifacts are the [executed notebook](../notebooks/01_data_preparation.ipynb), [dataset metrics](../reports/metrics/data_preparation.json), [EDA metrics](../reports/metrics/intent_eda.json), aggregate figures, preparation code and fictional tests. Local curated inputs and derived records require approved access.

## Sources and label decisions

The Office of the Registrar Winter 2024 FAQ yielded 25 entries across six pages. The one-page Student Fees FAQ yielded four. These counts include one substantive timetable instruction with a heading in place of a question. Four Student Fees entries overlap Registrar entries and two Registrar entries address the same missing timetable. The resulting seed has 24 canonical FAQs. Both PDFs are pinned by SHA-256. One answer spans pages, and the recipe joins it after skipping a repeated heading. It excludes ancillary contact headers, calendar dates and standalone form lists. The local source manifest records per-entry page spans, alternate evidence, edition, coverage, checksum, limitations and redistribution status.

Twenty-three seed entries are marked historical and unverified. One entry is marked conflicting because the payment-schedule texts describe different timing and eligibility details. Both statements remain in the local manifest for Koushik. The documents provide historical examples of student needs. Current dates, fees, contacts, procedures and entitlement decisions require official verification.

| Frozen label | Canonical FAQ groups | Independent groups in dataset | Intent rows | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `financial_aid_awards` | 10 | 11 | 34 | 24 | 5 | 5 |
| `tuition_payments` | 5 | 9 | 25 | 18 | 3 | 4 |
| `refunds_withdrawals` | 2 | 8 | 20 | 15 | 3 | 2 |
| `course_registration` | 3 | 7 | 25 | 17 | 3 | 5 |
| `timetable_access` | 2 | 8 | 30 | 19 | 9 | 2 |
| `student_portal_access` | 1 | 7 | 19 | 15 | 2 | 2 |

The historical seed retains one records-consent FAQ. The corpus defers a separate records label because the materials cover consent and list forms with limited explanatory detail. The six active labels describe distinct actions. Directing a question to an intent does not establish that a verified answer exists. The annotation boundaries and label IDs are in the [data contract](data_contract.md).

## Curation, split and validation

The 153 intent rows contain 23 original FAQ questions and 130 Codex-generated synthetic examples. The originals and all semantically equivalent variants use the canonical FAQ group. The remaining groups represent 27 distinct fictional scenarios with their own wording variants. Examples were drafted individually, using conversational and formal wording, abbreviations and occasional spelling mistakes. The production model revision of the Codex assistant was unavailable. The curated inputs preserve the actual strings and source relationships, so rebuilding makes no calls to an AI tool.

Review focused on the main requested action, source fidelity, independently meaningful situations, privacy, and the boundary between a single intent and clarification. Related timetable symptoms, enrollment changes and payment questions were grouped with their source when they represented the same task. Unicode normalization, case folding, punctuation handling and whitespace collapse produce keys for duplicate checks. Model-facing text preserves punctuation and negation. A token Jaccard threshold of 0.60 or character similarity of 0.86 flags near duplicates between groups. The sole flagged pair uses similar application wording for two distinct funding processes. The local review records its disposition. A lexical threshold cannot detect every semantic overlap.

Seed `42` gives reproducible class-level group quotas targeting 70/15/15. A fixed series of seeded assignments balances row counts within those quotas using group sizes and labels. Training has 108 rows and 36 groups (70.59% of rows), validation has 25 rows and 7 groups (16.34%), and test has 20 rows and 7 groups (13.07%). Every active label appears in each split. The separate fallback evaluation has 24 synthetic rows in 12 groups. Validation and test each have 12 rows in six groups, evenly split between ambiguous and out-of-scope cases.

Validation found zero duplicate normalized queries, conflicting labels, broken FAQ references, group leakage or normalized text overlap. The CLI verifies the frozen split, source and dataset hashes on each rebuild. Future work should tune on validation and reserve test for final evaluation. Some held-out class counts come from one independent group. The synthetic majority and the historical source domain limit generalization to real student queries.

## Local reproduction and handover

1. Start from this branch with the documented .venv and place the two original PDFs in `course_materials/`. Use the authorized course copies. The recipe checks both PDF hashes and page counts.
2. Obtain the local Phase 2 bundle from Ubaid through a course-authorized, access-controlled handover. A prepared ZIP is available locally at `data/private/phase2/phase2-handover.zip`. It contains the extraction recipe, curated intent and fallback examples, near-duplicate review, frozen hashes and group assignments, reference CSVs, and local audit files. Obtain the original PDFs through the course. Extract into the repository root to preserve the paths. The archive includes a `data/private/phase2/handover_checksums.json` file with SHA-256 sums for the bundled files.
3. Rebuild, run the tests and execute the analysis in the activated project environment.

```bash
python -m src.data_preparation
python -m pytest -q
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/01_data_preparation.ipynb
```

On PowerShell without script activation, use `.\.venv\Scripts\python.exe` in place of `python`. The notebook checks that it is running under the project .venv. Rebuilds use the recorded split. The `--freeze` option is for creating a new audited dataset version and refuses to overwrite an existing freeze. Run `python -m src.data_preparation --help` for the optional paths used when validating a rebuild in an empty output directory.

The CLI writes `faq_seed.csv`, `intent_dataset.csv` and `fallback_evaluation.csv` under `data/processed/`, the source manifest and group assignments under `data/private/phase2/`, and dataset metrics under `reports/metrics/`. The notebook writes six figures under `reports/figures/` and `intent_eda.json` under `reports/metrics/`. Unit tests use fictional fixtures and do not depend on either PDF. The full preparation command is the local end-to-end check.

Redistribution permission for the supplied documents and derived text has not been established. Keep the original PDFs, local bundle, row-level artifacts and frozen input files out of public Git, DVC remotes, and GitHub Pages. Arrange course-authorized access with Ubaid before transferring the bundle. A public clone contains code and aggregate outputs. An exact rebuild requires the two source PDFs and private curated inputs. Phase 3 reuses this CLI in the DVC preparation stage and verifies the resulting hashes before training. Phase 4 verified the original freeze and scored the reserved test groups using the approved models. The newer local archive includes the Phase 2 inputs and frozen outputs. See the [team handover](team_handover.md).
