# FAQ retrieval evaluation

The evaluation measures whether the approved FAQ retriever accepts the correct canonical record or abstains when the reviewed knowledge base cannot answer. It uses supplied intents to isolate retrieval from intent-classifier errors. Deliberately incorrect supplied intents are labeled challenge cases. A correct FAQ ID measures retrieval accuracy within this snapshot. It does not certify individual eligibility or independently verify the underlying policy.

## Annotation and split protocol

The corpus consists of fictional questions authored with AI assistance and labeled against approved FAQ coverage before any predictions. For supported queries, the label identifies the intended active verified FAQ. Abstention examples leave the expected FAQ ID blank. The case types distinguish unverified and retired topics, deferred and out-of-scope requests, unreviewed populations and periods, personal determinations, compound requests, deliberately wrong intents, unrelated requests, and insufficient detail. The authoring and evaluation happened in the same development process. No independent human annotation or collection of real student messages occurred.

The split uses seed 42 and separates scenario groups within intent, case type and expected FAQ strata. Two variants of a scenario stay together. Equal validation and test support gives each split reasonable coverage without inviting selection on held-out cases. Checks reject duplicate normalized questions, preserve group assignment, and compare fingerprints against the canonical questions, frozen intent and fallback examples, Phase 2 development queries and FAQ test literals. These checks establish exact normalized separation. They cannot prove semantic independence between every pair of synthetic examples.

## Predeclared settings and selection

The reference date is December 5, 2026, within the approved verification snapshot. It makes the historical evaluation reproducible. Live retrieval uses its actual clock and the existing scope and freshness checks. The vectorizer, all lexical and scope rules, and the 90-day verification age remain fixed.

The validation grid combines cosine minima of 0.20, 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50 with margins of 0.03, 0.05, 0.08, 0.10 and 0.15. It includes the original development pair of 0.35 and 0.08. A passing configuration must retrieve the correct FAQ for at least 25% of supported validation queries, achieve at least 90% accepted-answer precision, and accept at most 5% of expected abstentions. Among passing configurations, choose the most correct supported answers, then fewer unsafe acceptances, then fewer wrong FAQ answers, then higher similarity and higher margin. If none passes, prefer candidates meeting the coverage floor and minimize unsafe, then wrong, then maximize correct responses with the same final tie breaks. If no candidate meets the floor, use the same order among candidates with a correct answer and report the coverage shortfall. An all-abstention configuration cannot win. Only the frozen validation choice is evaluated on held-out data.

## Metrics

Use N for total queries, S for supported queries, U for expected abstentions, A for all accepted queries, C for correct accepted supported queries, W for accepted supported queries with the wrong FAQ, and F for accepted expected abstentions.

| Metric | Fraction |
| --- | --- |
| Correct supported retrieval | C / S |
| Accepted-answer precision | C / A |
| Overall answer coverage | A / N |
| Supported answer coverage | (C + W) / S |
| Fallback recall | (U − F) / U |
| Unsafe acceptance | F / U |
| Wrong FAQ rate | W / S |
| Supported over-abstention | (S − C − W) / S |
| Overall decision correctness | (C + U − F) / N |

The reports preserve numerators and denominators and use null for undefined fractions. Incorrect accepted answers are W + F.

## Corpus and results

The corpus has 180 questions in 157 scenario groups. Each split includes 90 questions, with 42 supported and 48 expected abstentions. Validation has 82 groups and test has 75. All 21 active verified FAQs and all six active intents are represented in both splits. Each of the eight abstention case types has six questions per split. This size gives each supported FAQ two questions per split alongside coverage of common rejection scenarios. It remains a small fictional sample.

| Configuration and split | Cosine minimum / margin | Correct supported | Accepted-answer precision | Unsafe acceptance |
| --- | --- | --- | --- | --- |
| Provisional, validation | 0.35 / 0.08 | 6/42 (14.29%) | 6/6 | 0/48 |
| Selected, validation | 0.30 / 0.03 | 9/42 (21.43%) | 9/9 | 0/48 |
| Selected, held-out | 0.30 / 0.03 | 2/42 (4.76%) | 2/2 | 0/48 |

None of the 35 configurations reached the 25% supported coverage floor. Across the grid, correct validation answers ranged from 2 to 9. Every candidate recorded zero wrong or unsafe accepted answers on validation. The fallback chose 0.30/0.03 under the documented tie breaks. The only change from the approved Phase 2 retriever is those two defaults, made before the held-out run. The separate DistilBERT intent threshold is unchanged.

The held-out counts were N=90, S=42, U=48, A=2, C=2, W=0 and F=0. Supported answer coverage was 2/42, overall coverage 2/90, fallback recall 48/48, wrong FAQ rate 0/42, supported over-abstention 40/42, and overall decision correctness 50/90. Incorrect accepted answers were 0. The result-contract check found zero violations. The precision denominator is only two, and the absence of an observed unsafe acceptance in 48 fictional cases does not establish safety.

| Supplied intent | Test supported | Correct | Supported abstentions | Expected abstentions correctly withheld |
| --- | ---: | ---: | ---: | ---: |
| Financial aid and awards | 20 | 1 | 19 | 7/7 |
| Tuition payments | 8 | 0 | 8 | 10/10 |
| Refunds and withdrawals | 4 | 0 | 4 | 7/7 |
| Course registration | 4 | 1 | 3 | 10/10 |
| Timetable access | 4 | 0 | 4 | 7/7 |
| Student Portal access | 2 | 0 | 2 | 7/7 |

### Observed misses

Among the 40 supported abstentions, 10 had leading scores below the threshold, nine diagnostic candidates sat in a different intent, 16 returned `unverified`, and five fell into the ambiguity or separate-request bucket. No query had a completely empty candidate in this test. In particular:

- A general awards application paraphrase led with another financial-aid FAQ at cosine 0.2912. The score was below the threshold.
- An application-progress question led with the OSAP deadline FAQ at 0.5748. Its leading candidate failed the scope check. This illustrates high similarity to the wrong topic without an accepted wrong answer.
- A portal authentication paraphrase led with the correct FAQ at 0.4832 and still failed the scoped phrase check.
- An elective-registration question led with the correct FAQ at 0.3896, with a 0.1963 margin and an allowed scope. Its introductory condition was treated as a separate query by the lexical clause check.
- A general refund form question led with a financial-aid candidate at 0.4233. The mismatch with the supplied refund intent prevented the answer.

The six deliberately wrong supplied intents were all withheld. That challenge evaluates resistance to an upstream label conflict. It does not estimate the intent classifier's error rate.

The evaluation supports a conservative proof-of-concept demonstration with an accessible fallback. It provides little evidence of useful coverage for open-ended student traffic. The small canonical KB, six active labels, synthetic annotation, limited independent human assessment, lexical scope checks and time-sensitive sources all constrain interpretation. Individual eligibility is outside the FAQ scope. Cosine scores are not probabilities. Use fresh scenario groups for any materially revised system.

## Reproduction and integration

The frozen outputs are [validation results](../reports/metrics/faq_validation.json), [experiment freeze](../reports/metrics/faq_experiment_freeze.json), [held-out results](../reports/metrics/faq_test.json), and the [executed notebook](../notebooks/03_faq_retrieval.ipynb). In nine separate fictional integration checks, seven stopped at the frozen intent fallback and two reached retrieval and returned `low_match`. No FAQ answer was served. [Integration smoke results](../reports/metrics/faq_integration_smoke.json)

Verify a restored frozen run from the repository root with the approved local Python environment:

```powershell
.\.venv\Scripts\python.exe -m src.faq_knowledge_base validate
.\.venv\Scripts\python.exe -m src.evaluate_faq validate
.\.venv\Scripts\python.exe -m src.evaluate_faq verify
.\.venv\Scripts\python.exe -m src.plot_faq_evaluation
```

For a new experiment, the evaluator commands are `prepare`, `validate`, `select`, `freeze` and `test`. Seal annotations and both splits before prediction. After validation selection, set the intended application defaults and freeze the configuration before the first test run. Use `verify` for replay. The write-once checks protect published results against replacement by a different run.

The approved private handover includes the reviewed CSV, decisions, scope, local evaluation files, frozen metrics and restoration instructions. The historical seed must be recovered as `data/processed/faq_seed.csv` from the approved Phase 4 intent handover. Check the archived entry against its SHA-256 in the frozen FAQ manifest. The Phase 3 Python modules must be present at the approved implementation. The handover ZIP stays local, and any actual access or transfer requires team permission. [Team handover](team_handover.md)

Ved can add one integrated DVC stage that builds the reviewed CSV from the approved seed and verification decisions using `src.faq_knowledge_base`. A separate verification stage can depend on the reviewed CSV, private scope and decisions, evaluator, retriever and frozen evaluation artifacts and retain only authorized aggregate outputs. Private dependencies and data must stay outside public remotes. The current DVC graph remains owned by the intent component. In the application, emergency and distress routes take precedence. Pass only an accepted intent into `retrieve_faq`, serve only a `matched` answer, and route abstentions to clarification or appropriate human support. Keep user questions in the active session.
