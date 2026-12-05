# Reviewed FAQ knowledge base

The reviewed FAQ dataset provides local, dated answers grounded in official Conestoga College guidance and Ontario's OSAP guidance. It preserves all 24 canonical IDs and the existing intent labels. The Winter 2024 Office of the Registrar and Student Fees FAQs establish the original topics and provenance. Current official sources establish what the reviewed answer can say.

## Review method

For each canonical ID, compare the historical question and answer against relevant sections of official public pages. Record the URL, title, section, applicable term or effective date if published, population, limitations, and a short paraphrase of the evidence. Retain the original PDF and page references, including alternate citations, in the private review record. Narrow an answer when the sources support only part of the historical question. Keep deadlines relative or link to the applicable official calendar when dates vary by term or program.

| Verification status | Use |
| --- | --- |
| `verified_current` | Official evidence supports the full revised answer within its recorded scope. |
| `historical_unverified` | The available current evidence is insufficient. |
| `conflicting` | A material disagreement remains unresolved. |
| `retired` | The original question or process is obsolete. Preserve the ID and record the reason. |

All 24 IDs were reviewed on December 4, 2026 using 17 distinct official URLs. The resulting dataset has 22 verified rows (91.67%), one unverified row, one retired row, one resolved historical conflict and zero unresolved conflicts. All six active intents have verified coverage, with 21 verified rows across those intents. The remaining verified row is the deferred records-consent topic, `faq-012`. Nine verified decisions record a material difference between the historical and current published instructions. The count describes differences in guidance, including clarified population rules. It establishes neither an effective date for each change nor retrieval performance. [Aggregate verification metrics](../reports/metrics/faq_verification.json)

## Current sources and important decisions

- **Financial aid and awards.** The college and Ontario distinguish OSAP course-load categories and deadlines. Conestoga requires a separate part-time application for each term that needs funding. Use the current awards calendar and check full-time, co-op and Career Management in Canada eligibility. [Conestoga OSAP and aid](https://www.conestogac.on.ca/student-financial-services/osap-and-aid) · [Ontario OSAP eligibility](https://www.ontario.ca/page/learn-about-osap) · [Ontario OSAP application and deadlines](https://www.ontario.ca/page/how-apply-osap) · [After you apply for OSAP](https://www.ontario.ca/page/after-you-apply-osap) · [Conestoga awards](https://www.conestogac.on.ca/student-financial-services/awards)
- **Payments and the `faq-016` conflict.** The Winter 2024 PDFs disagree on timing and eligibility. The current payments page displays 2026–2027 fee dates and publishes a self-service schedule for students with a Canadian address and, where applicable, a valid study permit on file. At least 50% of the term invoice must be paid and posted before opting in. The page lists the closing rule as nine calendar days after term start and the balance deadline as 30 days after term start. The $150 administration charge for enrolling in the schedule is separate from the ordinary late-payment fee. The approved invoicing procedure covers normal due dates and sponsor arrangements. The self-service terms come from the operational payments page, which shows no separate effective date for those terms. Students should confirm the exact window for their invoice in the portal or with Student Fees. [Payments and invoicing](https://www.conestogac.on.ca/admissions/paying-your-fees/payments-invoicing) · [Student Fee Invoicing and Payment Procedure](https://www.conestogac.on.ca/policies/student-fee-invoicing-and-payment-procedure)
- **Payment methods and receipts.** The Student Portal routes card and debit payments through Flywire. The international guidance also lists Convera. The verified payment-posting answer includes the online banking processing estimate and points receipt requests to Student Fees. A current public download path for a tuition receipt could not be confirmed. The Winter 2024 account-balance FAQ, `faq-017`, is retired. [Payments and invoicing](https://www.conestogac.on.ca/admissions/paying-your-fees/payments-invoicing) · [International fees and payment](https://www.conestogac.on.ca/international/apply-to-conestoga/fees-and-payment)
- **Refunds and withdrawal.** The current general guidance describes separate withdrawal and refund forms and identifies cases with additional documents. Read the scope and deadlines for the applicable student population. The reviewed general refund answer gives no college-wide processing estimate. [Refunds and withdrawals](https://www.conestogac.on.ca/admissions/paying-your-fees/refunds-withdrawals) · [Program and Course Withdrawal and Refund Procedure](https://www.conestogac.on.ca/policies/program-and-course-withdrawal-and-refund-procedure) · [Student forms](https://www.conestogac.on.ca/admissions/registrar-office/student-forms)
- **Registration and portal access.** The returning-student guide includes fees or a completed payment schedule, photo upload, invoice confirmation and international document steps. It also gives program-specific limits on course and block changes. The held-enrolment menu and historical time limit in `faq-022` could not be confirmed from public guidance. Student records consent remains a deferred topic. [Returning students](https://www.conestogac.on.ca/current-students/returning-students) · [New-student registration checklist](https://orientation.conestogac.on.ca/myChecklist/complete-registration-checklist) · [Full-time cohort enrolment procedure](https://www.conestogac.on.ca/policies/student-enrolment-procedure-full-time-cohort-program-procedure) · [College portals](https://it.conestogac.on.ca/support/yourportals) · [IT password and MFA help](https://it.conestogac.on.ca/support/password) · [Student forms](https://www.conestogac.on.ca/admissions/registrar-office/student-forms) · [College privacy guidance](https://www.conestogac.on.ca/privacy-and-freedom-of-information)

## Local evidence and reproducibility

Use the approved local `data/processed/faq_seed.csv` and the access-controlled review file at `data/private/faq_verification/decisions.json`. The original Phase 2 provenance remains in `data/private/phase2/source_manifest.json`. Obtain the reviewed decisions through an approved team handover. The evidence and generated `data/processed/faq_kb.csv` are Git-ignored. Share the aggregate metrics and original summaries with public citations. Keep the course PDFs, question-level data and source evidence local.

The review file is UTF-8 JSON with `schema_version` set to `1` and a `records` object keyed by each canonical FAQ ID. Each decision has the following fields.

| Fields | Meaning |
| --- | --- |
| `topic`, `question`, `answer`, `status`, `checked_on` | Topic, reviewed text, decision and actual ISO review date. |
| `original_status`, `historical_references` | Seed status and a list of objects with each original `document` and one-based `page`. |
| `scope_type`, `eligibility`, `scope`, `limitations` | Use `general`, `conditional`, `deferred` or `unsupported` for the scope type. Include material conditions in the answer itself. |
| `differences`, `justification`, `redistribution`, `policy_changed` | Source comparison and decisions. Use a Boolean for `policy_changed`. |
| `conflict_resolution` | Use `none`, `unresolved` or `resolved`. A verified resolution requires distinct official sources. |
| `sources` | Ordered evidence objects with `title`, exact `url`, `section`, paraphrased `evidence`, and `effective_context` (or JSON null). Add a positive `page` for PDF sources. The first source supplies the verified CSV citation. |

From the repository root using the existing Windows environment:

```powershell
.\.venv\Scripts\python.exe -m src.faq_knowledge_base build
.\.venv\Scripts\python.exe -m src.faq_knowledge_base validate
```

The builder checks the decision structure, exact hostnames, dates, source references, and canonical IDs, and writes the existing nine-column CSV plus public JSON counts. Validation compares both artifacts byte for byte with the expected serialization. Both commands can run offline. A structural check cannot confirm a source still says the same thing. Refresh eligibility, term dates and time-sensitive instructions against the official pages before serving or demonstrating them.

## Retrieval and DVC integration

Future retrieval can use the same IDs to read eligibility and scope from the local decisions alongside the CSV. Select only current verified rows in the six active intents and use a safe fallback for individual eligibility, account-specific requests, ambiguity, unsupported populations or insufficient evidence. Review the limited posting scope of `faq-014` and the unverified status of `faq-022` before testing those queries. [Shared FAQ contract](data_contract.md#faq-knowledge-base)

For integrated DVC, Ved can use the deterministic builder as a separate stage with the historical seed, reviewed decisions and builder code as dependencies. The local CSV is an output and the aggregate JSON can be a metric. Coordinate artifact handling so that private inputs and outputs stay local. The existing DVC graph covers the frozen intent experiment.
