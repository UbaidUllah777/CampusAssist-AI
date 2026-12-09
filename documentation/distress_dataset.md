# Preparing the distress dataset

The distress dataset is a fictional benchmark for deciding whether a student affairs portal should offer personal support. The [annotation guide](distress_annotation_guide.md) defines both labels and covers ordinary frustration, ambiguous language, negation, quotations, counselling requests and complex administrative cases.

## Source and provenance

The frozen snapshot has 400 messages in 100 scenario groups. Each group contains four individually written alternatives preserving the same scenario and label. There are ten categories, each with five label-0 groups and five label-1 groups. The categories cover assessment, money, housing, belonging, health, counselling, family, work, administration and daily life. The size follows from this coverage. Codex authored and annotated all examples as synthetic. Each group has a private rationale, category, generation method, ID mapping and review status. Independent human annotation and review are pending.

The first length audit showed longer support-positive messages. The final wording was selected from individually authored variants to reduce this difference. Both labels now average 16.04 words, with medians of 16 and 17 for labels 0 and 1 respectively. The overall range is 8 to 26 words and the overall median is 16. The figure uses the same complete 8?26 word range for both labels and plots missing counts as zero. The distributions still differ in shape and median despite equal means. Those differences and the wording of the messages may affect evaluation. The deliberately balanced fictional label distribution does not estimate demand for support on campus.

## Rebuild and verify

Run from the repository root in the verified Windows PowerShell environment. The private source is `data/private/distress/scenarios.txt`. Exact reproduction of the current review uses the restored frozen intent and fallback CSVs and the original aggregate report. Use the approved local copies. The freeze manifest authenticates the aggregate report, which records the original reference scope and the exact hashes of checked inputs.

```powershell
.\.venv\Scripts\python.exe -m src.distress_data_preparation build
.\.venv\Scripts\python.exe -m src.distress_data_preparation verify
.\.venv\Scripts\python.exe -m src.plot_distress_dataset
```

The build validates the input, assigns whole groups and writes the processed CSV and aggregate statistics. When a freeze is present, it requires the rebuild to match its hashes before recreating missing outputs. It refuses to replace a differing existing output. The verifier compares the rebuilt bytes to the manifest and materialized outputs. The plotting command reads only aggregate JSON. To recreate the frozen snapshot elsewhere, obtain the approved fictional source, freeze manifest and reference inputs through their authorized channels. Preserve the source file as bytes and keep the resulting CSV and private provenance local. If the historical aggregate report is missing, restore its original bytes from the review package before rebuilding. The original manifest and report format were preserved during the review corrections.

| Output | Location |
| --- | --- |
| Processed six-column CSV | `data/processed/distress_dataset.csv` |
| Source, provenance, configuration, assignments and SHA-256 freeze | `data/private/distress/` |
| Public summary | `reports/metrics/distress_dataset.json` |
| Aggregate figures | `reports/figures/distress_class_support.png`, `reports/figures/distress_text_length.png` |

## Grouped splitting and leakage checks

Seed 42 breaks group ordering ties after sorting the group IDs. The splitter reserves representation for both labels and allocates per-label group quotas near 70/15/15. Larger groups are assigned first within the quotas to balance row counts. For 50 groups per label, fractions tie at 7.5 groups each for validation and test. The fixed split order gives the extra group to validation in each label.

| Split | Messages | Independent groups | Label 0 / label 1 | Groups per label |
| --- | ---: | ---: | ---: | ---: |
| Train | 280 (70%) | 70 | 140 / 140 | 35 |
| Validation | 64 (16%) | 16 | 32 / 32 | 8 |
| Held-out test | 56 (14%) | 14 | 28 / 28 | 7 |

Splits are balanced by label and group totals. Validation has no counselling groups, and test has no work groups. Reviewers should account for this category coverage when interpreting later results. Model inputs should use only `text`. Query IDs, scenario IDs, provenance and category are audit fields and can leak information about the data design.

The validator checks the schema, unique IDs, required text, integer labels, origin and split enums, normalized text clashes, label consistency and group isolation. The lexical audit uses the repository normalizer and flags token-set Jaccard of at least 0.60 or ordered character similarity of at least 0.86. It also counts repeated four-token openings across distinct groups. The frozen corpus has zero exact normalized duplicates and zero cross-group or cross-split near pairs under those rules. It also had zero exact or near pairs against 153 intent and 24 fallback messages. The private FAQ knowledge base and evaluation CSVs were unavailable for overlap checks. Lexical thresholds and opening counts cannot establish semantic independence. Held-out groups remain sealed for the evaluation milestone.

## Auditing later FAQ restoration

Run this after restoring authorized optional FAQ files.

```powershell
.\.venv\Scripts\python.exe -m src.distress_data_preparation audit-optional
```

The command verifies the original freeze and required references first, then audits currently available FAQ inputs with the same lexical thresholds. Missing inputs are listed explicitly. It writes a reproducible, content-addressed JSON report under `data/private/distress/optional_audits/`. Each report records the dataset and freeze hashes, reference hashes, counts, and candidate distress query IDs and FAQ row positions. It contains no FAQ text. Exact or near candidates return exit status 2 and block integration review pending adjudication. The original dataset, manifest and historical aggregate report stay intact even when new optional overlaps are found.

## Privacy and future DVC integration

The review package contains public code, synthetic test fixtures, aggregate evidence and hashes. The separate Git-ignored private dataset review archive contains the complete fictional source, CSV, rationales, split assignments and private opening evidence for authorized independent review. Independent human annotation and review remain pending. Keep the processed CSV, source, review drafts, provenance and frozen assignments in their existing ignored paths.

A future local DVC preparation stage could invoke the build command with the preparation code, annotation guide, frozen private source and audit reference inputs as dependencies. It could declare the CSV, provenance and split assignments as local outputs and the aggregate JSON as a metric. Coordinate the stage with the integrated pipeline owner and keep private payloads outside public remotes. This milestone leaves the existing DVC files intact.
