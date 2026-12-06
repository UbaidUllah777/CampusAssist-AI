# FAQ retrieval improvement

Phase 3B is one paired experiment with a separate alias-based retriever. The original Phase 3 run at `3e5dc07dcf06a6c9fcc3940fbe5e92635880ac38` remains independently reproducible. Its historical held-out result was 2/42 correct supported answers, 2/2 accepted precision and 0/48 unsafe acceptances. The 40 supported abstentions included 10 low-similarity queries, nine cross-intent diagnostic leaders, 16 verification or scope blocks and five ambiguity or distinct-request blocks. These categories motivated work on ranking and scope vocabulary. The historical data belongs to development evidence.

## Representation and safeguards

The private inventory has 63 AI-authored question aliases, three per active verified FAQ. Each record specifies its canonical ID, origin, rationale, scope type and optional multiword anchor. Aliases were checked against the existing decisions, eligibility and exclusions before authoring the fresh corpus. They add student phrasing, common terms and abbreviations for the same actions. The KB, approved answers and sources remain authoritative. The inventory binds to exact KB, decisions and base scope bytes by SHA-256. The application loader also pins the inventory's own SHA-256. The deferred, retired and historically unverified canonical records remain indexed and have no new aliases.

Both variants fit word and bigram TF-IDF on the 24 canonical questions and 63 aliases. Each query is scored with cosine similarity. V2 takes the maximum per canonical ID because a strong match to one valid phrasing should survive weaker matches to others. The margin compares two distinct IDs, and score ties use ascending FAQ ID. Equal alias counts among the 21 active FAQs limit count imbalance. Max scoring and fitting IDF over the expanded index still affect the relative opportunities and scores for each FAQ.

Global ranking considers all FAQ IDs. The intent-aware variant can consider in-intent candidates only when a conflicting global leader is less than 0.025 ahead and lacks a matching topic anchor. Unservable records still compete across intents, and both variants honor global blocked-topic phrases before accepting an answer. A leading unservable topic is withheld. Reviewed multiword anchors are additive. The original exclusions, period windows, review date and source validation remain in force. The clause detector still treats disjoint anchored topics and independent requests conservatively. V2 additionally recognizes connectors such as “and then” and “as well as” when checking for a second request. Introductory qualifiers can still cause abstention.

## Experiment and selection

The assistant authored and annotated 180 fictional questions against the existing FAQ scope. Each split contains 90 questions, 42 supported and 48 expected abstentions. Validation has 90 scenario groups and test has 89. Both splits cover every active verified FAQ, all six intents, and six cases each of the eight abstention types. Seed 42 assigns intact groups within intent, case-type and gold-FAQ strata. Both systems received the same supplied intents, labels, reviewed snapshot and December 5, 2026 reference date. Incorrect intents were deliberately included as a challenge. The paired experiment isolates retrieval from intent inference.

The alias inventory, code and experimental rule were sealed before corpus authoring. The annotation and split hashes were sealed before scoring. The audit compared exact normalized questions with canonical and historical questions, aliases, the entire original Phase 3 corpus, frozen intent and fallback questions, accessible Phase 2 smoke examples and regression-test string literals. The near-duplicate check combined token-set Jaccard of at least 0.70 with an ordered character similarity of at least 0.88, including comparisons across fresh scenario groups. One draft was flagged and revised before sealing. The final corpus had zero exact conflicts and zero remaining flagged near matches. Only aggregate Phase 3 integration smoke output was available, so its original raw prompts could not be compared. These lexical checks do not establish semantic independence. Annotation and evaluation were carried out in the same AI-assisted development process, with no independent human annotation or real student messages.

Evaluation compared global and intent-aware ranking at similarities 0.22, 0.26, 0.30 and 0.34 and margins 0.03, 0.05 and 0.08. Every variant used a 90-day verification age. Passing required at least 25% correct supported retrieval, at least 90% accepted-answer precision and at most 5% unsafe acceptance. Selection favored more correct, fewer unsafe, fewer wrong, higher similarity, then higher margin. Exact ties favored global. If all failed, selection would prefer candidates meeting the coverage floor, prioritizing fewer unsafe and fewer wrong before more correct. Otherwise it would compare candidates with a correct answer under that ordering and report the shortfall. All-abstention cannot count as a successful improvement. The 50% supported-coverage objective was desirable and did not replace the three gates.

All 24 configurations passed validation. Both variants reached 24/42 correct supported answers. Global was selected at **0.30 similarity, 0.03 margin and 90 days** with 24/42 correct, 24/25 precision and 1/48 unsafe acceptance. The baseline on these same validation queries returned 11/42 correct, 11/14 precision and 3/48 unsafe. The original baseline always used its frozen 0.30, 0.03 and 90-day settings. The selected V2 settings were frozen before any held-out scoring. The published freeze supplies the intended V2 runtime settings.

## Held-out results

| Metric | Original retriever on fresh test | V2 on fresh test |
| --- | ---: | ---: |
| Correct supported retrieval | 10/42 | 23/42 |
| Accepted-answer precision | 10/10 | 23/26 |
| Overall answer coverage | 10/90 | 26/90 |
| Supported answer coverage | 10/42 | 23/42 |
| Fallback recall | 48/48 | 45/48 |
| Unsafe acceptance | 0/48 | 3/48 |
| Wrong FAQ rate | 0/42 | 0/42 |
| Supported over-abstention | 32/42 | 19/42 |
| Overall decision correctness | 58/90 | 68/90 |
| Incorrect accepted answers | 0 | 3 |
| Queries with contract violations | 0/90 | 0/90 |

V2 recovered 15 supported matches and lost two supported matches. Both engines answered eight queries correctly and correctly withheld 45. Seventeen supported queries were withheld by both. Five decisions worsened overall. The three new incorrect acceptances were unsupported queries, with no wrong canonical ID on supported queries. V2 had 22 remaining decision errors. It achieved 54.76% correct supported retrieval, 88.46% precision and 6.25% unsafe acceptance. It missed the held-out precision and unsafe-acceptance gates.

| Supplied intent | Correct supported, baseline | Correct supported, V2 | Unsafe, baseline | Unsafe, V2 |
| --- | ---: | ---: | ---: | ---: |
| Financial aid and awards | 7/20 | 9/20 | 0/8 | 0/8 |
| Tuition payments | 1/8 | 4/8 | 0/8 | 0/8 |
| Refunds and withdrawals | 1/4 | 2/4 | 0/8 | 1/8 |
| Course registration | 1/4 | 4/4 | 0/8 | 0/8 |
| Timetable access | 0/4 | 3/4 | 0/8 | 1/8 |
| Student Portal access | 0/2 | 1/2 | 0/8 | 1/8 |

The unsafe cases involved an unreviewed guest population for portal access, a personalized timetable operation, and a compound refund-form request that also sought an individual refund decision. The lexical checks missed those formulations. The baseline's 32 supported abstentions on the fresh test broke down into six low similarity, seven cross-intent candidates, 15 verification or scope blocks, and four ambiguity or separate-request blocks. For V2's 19, the corresponding counts were five, four, seven and three. These are diagnostic groupings of returned statuses and candidate IDs. V2 withheld all six wrong-intent challenges. Coverage gains come from the paired fictional comparison and do not establish operational reliability.

Full intent and case-type denominators, statuses and response-contract checks are in the [held-out metrics](../reports/metrics/faq_v2_test.json). See the [validation grid](../reports/metrics/faq_v2_validation.json), [freeze](../reports/metrics/faq_v2_experiment_freeze.json), [paired transitions](../reports/metrics/faq_v2_comparison.json), and [executed notebook](../notebooks/03b_faq_retrieval_improvement.ipynb).

## Integration decision

Ved should use a guided list of verified FAQ topics with clarification and authorized human fallback for the demonstration. Keep free-text V2 offline for review. Its paired result increases coverage and misses safety targets. The original canonical retriever remains available as the historical comparator. The separate experimental entry point is `from src.faq_retrieval_v2 import retrieve_faq`. It returns `status`, `faq_id`, `answer`, `score` and `source_url`. Only a verified `matched` result includes an answer and link. It fails closed when the local snapshot or frozen configuration is missing or invalid. Live freshness and scope use the local clock. Individual decisions still require the appropriate official route.

The [integration smoke](../reports/metrics/faq_v2_integration_smoke.json) deliberately mixes eight supported demonstrations and four safety probes. Seven stopped at the original intent fallback, five reached retrieval, three returned the intended FAQ, two abstained and zero incorrectly answered. These 12 cases are a functional probe. Eleven separate safety checks against the reviewed snapshot abstained as expected, and one supported control matched. Keep emergency and distress routes ahead of FAQ routing and honor the frozen intent fallback. The test cases illustrate known safeguards alongside the three held-out failures in different formulations.

Future integrated DVC can declare the authorized seed and decisions as KB build dependencies, then validate the KB, base scope, aliases and frozen configuration before serving controlled FAQ requests. A separate offline replay stage can use the two retrievers, evaluators and grouped local corpus to verify aggregate outputs. Keep local datasets, lexical metadata and source materials out of public remotes. The current DVC files and intent model were left intact.

## Reproduce the frozen experiments

Restore the two approved local handovers as described in the [team handover](team_handover.md). Use the project Python environment and run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.faq_knowledge_base validate
.\.venv\Scripts\python.exe -m src.evaluate_faq verify
.\.venv\Scripts\python.exe -m src.evaluate_faq_v2 verify
```

V2 replay validates hashes, reproves the split, repeats the validation grid, checks the chosen configuration, and reproduces the paired held-out metrics and private details byte for byte. The original Phase 3 verifier remains separate. For a future independent experiment use `preregister`, then prepare the new private annotation draft, followed by `prepare`, `validate`, `select`, `freeze` and `test`. Those write-once steps require an authorized fresh workspace and access to the prior local overlap inventory and datasets. For this exact run use `verify`. The public notebook produces figures from aggregate files alone; the review archive contains public fictional tests that use the existing baseline fixtures.

The assistant implemented the changes, drafted the aliases and fictional corpus, and ran the experiment. Koushik's personal walkthrough and recipient review of the private handover are pending.
