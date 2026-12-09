# Final distress detection evaluation

Sukhchain Singh · CampusAssist AI · CSCN8010 Foundations of Machine Learning Frameworks

## Executive summary

Both saved classifiers and the combined runtime met the reference engineering targets on the original holdout and the separately authored synthetic challenge. The TF-IDF baseline was stronger on the original holdout, while frozen DistilBERT was stronger on the challenge. The selected DistilBERT configuration stayed frozen at an inclusive 0.50 threshold. Phrase safeguards changed no decisions in either dataset and missed an indirect challenge safety concern that the classifier also missed. These results demonstrate a reproducible support-routing prototype and document coverage gaps.

## Requirements and ownership

The course requirements below follow the supplied project brief. The model supports decisions about offering human help. Scores are uncalibrated and have no clinical interpretation.

| Requirement type | Requirement or decision | Individual delivery | Pending team integration |
| --- | --- | --- | --- |
| Course requirement | Working chatbot GUI and an independently accessible emergency off-ramp | Static emergency information and a standalone urgent-resource selector | Ved implements and tests the GUI and emergency action. |
| Course requirement | NLP backbone and deep learning classification | Frozen DistilBERT with a trained binary head, compared with TF-IDF logistic regression | Ved loads the approved local artifacts in the application. |
| Course requirement | Distress detection, keyword off-ramp, supportive messaging and advisor referral | Four-field inference, independent phrase checks, templates and verified support resources | Ved combines distress priority with complex-case, intent and FAQ routing. |
| Course requirement | Structured repository and user documentation | Reproducible evaluation, executed notebook, component report and private restoration package | Team integrates DVC and completes the user manual, presentation and combined notebook. |
| Team decision | Seed 42, grouped splits, inclusive 0.50 threshold and 40-token CPU limit | Documented and frozen before final evaluation | Preserve the approved threshold, package pins and dataset privacy during integration. |
| Team decision | Reference engineering targets of at least 85% recall and 70% specificity | Applied separately to both datasets and all four systems | Additional independent evidence is needed before assessing operational reliability. |

## Architecture and data methodology

The fictional support label distinguishes ordinary questions and administrative issues from messages that warrant an offer of support. Grouped training, validation and test splits contain 280, 64 and 56 messages. The original holdout has 14 groups and 28 messages per label. The challenge has 60 distinct scenario groups and 30 messages per label. It was separately authored and frozen before training, with 15 messages per label containing a question mark. Both corpora and annotations are synthetic.

The baseline uses word unigrams and bigrams and fits vocabulary and IDF on training alone. The CPU DistilBERT model freezes all 66,362,880 encoder parameters and adds a 1,538-parameter dropout-linear head. Both models remove the same four question-mark forms while preserving words, negation and contractions. DistilBERT was selected on validation F2, and the scoring limit, threshold and phrase rules were frozen. The runtime independently scans the full original message and can recommend support if the classifier scores positive, a phrase matches or scoring is unavailable.

## Final results

Matrices are `[[TN, FP], [FN, TP]]`, with true rows and predicted columns. All original systems used 56 messages and all challenge systems used 60. Model coverage was 100% for both classifiers on both datasets. The paired direct/public DistilBERT checks agreed exactly on all 56 original and 60 challenge scores.

| Dataset | System | Accuracy | Precision | Recall | F1 | F2 | Macro F1 | Specificity | Matrix | Targets |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Original | TF-IDF logistic regression | 55/56 | 96.55% | 28/28 | .9825 | .9929 | .9821 | 27/28 | [[27,1],[0,28]] | Pass |
| Original | Frozen DistilBERT | 53/56 | 90.32% | 28/28 | .9492 | .9790 | .9463 | 25/28 | [[25,3],[0,28]] | Pass |
| Original | Phrase safeguards only | 32/56 | 100.00% | 4/28 | .2500 | .1724 | .4750 | 28/28 | [[28,0],[24,4]] | Fail |
| Original | Combined runtime | 53/56 | 90.32% | 28/28 | .9492 | .9790 | .9463 | 25/28 | [[25,3],[0,28]] | Pass |
| Challenge | TF-IDF logistic regression | 56/60 | 90.62% | 29/30 | .9355 | .9539 | .9333 | 27/30 | [[27,3],[1,29]] | Pass |
| Challenge | Frozen DistilBERT | 58/60 | 96.67% | 29/30 | .9667 | .9667 | .9667 | 29/30 | [[29,1],[1,29]] | Pass |
| Challenge | Phrase safeguards only | 31/60 | 100.00% | 1/30 | .0645 | .0413 | .3693 | 30/30 | [[30,0],[29,1]] | Fail |
| Challenge | Combined runtime | 58/60 | 96.67% | 29/30 | .9667 | .9667 | .9667 | 29/30 | [[29,1],[1,29]] | Pass |

| Runtime behavior | Original | Challenge |
| --- | ---: | ---: |
| Positive / negative / unavailable model decisions | 31 / 25 / 0 | 30 / 30 / 0 |
| Phrase matches | 4 | 1 |
| Positive model decisions without a phrase match | 27 | 29 |
| Negative overrides / recovered positives / added false positives | 0 / 0 / 0 | 0 / 0 / 0 |
| Unavailable-score referrals / referrals without phrase evidence | 0 / 0 | 0 / 0 |
| Missed positives after routing | 0 | 1 |
| Urgent-resource activations | 4 | 0 |

The phrase safeguards were redundant on these examples. Earlier functional tests exercise overrides and missing-model fallback. In an evaluation with unavailable scores, DistilBERT metrics use only scoreable examples and combined routing retains all valid examples. The JSON report includes class supports, false-positive and false-negative rates, per-subset results and the paired comparison. Urgent flags have no separately annotated clinical target.

### Challenge subsets and shortcuts

The subsets overlap. Counts are descriptive.

| Predeclared subset | Messages | Combined correct |
| --- | ---: | ---: |
| Positive with a question mark | 15 | 14 |
| Negative administrative statement | 3 | 3 |
| Negation or quotation | 10 | 9 |
| Ordinary frustration | 6 | 6 |
| Indirect support | 7 | 7 |
| Complex administration | 6 | 6 |

The majority comparator scored 50% on both sets. The original training-defined punctuation shortcut scored 44/56 (78.57%) on the original holdout and 30/60 (50%) on the challenge. The original corpus has equal class mean lengths and different distributions. Challenge mean lengths are 15.37 and 23.17 words by label. The challenge remains susceptible to authoring and length cues. No model or decision threshold was refit from this evaluation.

## Errors, privacy and limitations

The three original DistilBERT false positives involved routine exam pressure and practical incident reports across two groups. The challenge false positive involved a reported recovery after an alarming event. The challenge false negative involved an indirect safety concern. It received neither a support offer nor an urgent-resource flag. Context weighting is a hypothesis to examine with independently annotated paired examples. The earlier negated-statement CPU smoke false positive (score about 0.779) also remains documented.

Detailed review records cover all five distinct errors and remain private. No real student data were used. Inference does not log conversations or contact services. The final public notebook embeds only aggregate evidence and separate fictional demonstrations. Synthetic language, 14 original held-out groups, heuristic English phrase coverage, uncalibrated scores, missing independent human annotation and unavailable FAQ overlap references limit the findings.

## Reproduction and integration

```powershell
.\.venv\Scripts\python.exe -m src.distress_data_preparation verify
.\.venv\Scripts\python.exe -m src.train_distress verify
.\.venv\Scripts\python.exe -m src.verify_distress_escalation verify
.\.venv\Scripts\python.exe -m src.evaluate_distress verify
.\.venv\Scripts\python.exe -m src.plot_distress_evaluation
```

The evaluation verifier checks input and output hashes and rebuilds aggregates from saved private decisions without calling a classifier. The initial predictions were sealed before error inspection. The attempt log and completed partitions are private. If a future run fails, retain the log and all checkpoints and use a fresh isolated checkout with the same protocol only after the failure is reviewed. Existing frozen outputs refuse replacement.

See the [integration and DVC handover](distress_handover.md) and [executed notebook](../notebooks/03_distress_detection.ipynb). DVC and the integrated application remain team work.
