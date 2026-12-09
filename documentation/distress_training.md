# Training the binary distress classifiers

Phase 2 compares a small, transparent text baseline with the planned pretrained architecture. The TF-IDF pipeline learns which individual words and adjacent word pairs occur in the training messages. Logistic regression combines those features into a binary probability. DistilBERT tokenizes cleaned text into subwords. The frozen encoder converts those tokens into contextual representations. The classifier reads the 768 values at the first token and trains only a dropout and linear head with two output logits. The encoder's 66,362,880 parameters stayed unchanged. The head has 1,538 trainable parameters. Class order is 0 for no support signal and 1 for offer support. The reported score is the model's positive-class probability.

## Reproduce or verify locally

Use the verified Windows x64 CPython 3.13.7 CPU virtual environment. The original private dataset and exact split assignments, restored audit reference inputs, frozen challenge, and official pinned encoder snapshot must be available. Verify existing artifacts without fitting again.

```powershell
.\.venv\Scripts\python.exe -m src.distress_data_preparation verify
.\.venv\Scripts\python.exe -m src.train_distress verify
.\.venv\Scripts\python.exe -m src.plot_distress_training
```

For a fresh authorized reproduction, use a separate checkout with the same code, private inputs and pinned snapshot at the documented local path. Use an empty model output location for that checkout. Build and verify the challenge, preregister, train, and then verify.

```powershell
.\.venv\Scripts\python.exe -m src.distress_challenge
.\.venv\Scripts\python.exe -m src.train_distress preregister
.\.venv\Scripts\python.exe -m src.train_distress train
.\.venv\Scripts\python.exe -m src.train_distress verify
```

The Phase 2 output is `model/distress/phase2/`. It contains a locally generated joblib pipeline, a safetensors head, aggregate validation results, the original preregistration and an experiment manifest. The manifest records selected model and threshold, preprocessing, software versions, architecture, artifact hashes, encoder revision, and the frozen dataset, split and challenge fingerprints. The verifier checks those inputs and the weight artifact metadata. It checks the joblib hash without deserializing the pickle. A hash establishes consistency with the trusted freeze, so accept model bundles only through an authorized private transfer. Restore the matching ignored model files and private preregistration and challenge records before verification. The training command refuses an existing experiment directory. Freeze metadata for future keyword rules belongs to a separate milestone.

## Punctuation shortcut and data split

Use only the message text for prediction. For both models, replace ASCII, full-width, small and Arabic question marks with spaces. Apply NFC normalization, collapse whitespace and strip leading and trailing space. This retains meaningful words, negation, contractions and other punctuation. Apply the same cleanup to future classifier inputs. The baseline lowercases for vocabulary fitting, and the uncased tokenizer handles casing for DistilBERT.

The original corpus contains question marks in 164/200 label-0 messages (82%) and 45/200 label-1 messages (22.5%). An intentionally superficial rule predicts 0 when a question mark appears and 1 otherwise. It scored 223/280 (79.64%) on training and 52/64 (81.25%) on validation before cleanup. A majority comparator that resolves the balanced tie as label 0 scores 50% on both splits.

| Split and class | Messages | With question mark | Mean words | Median words | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train, label 0 | 140 | 114 (81.43%) | 15.91 | 16 | 8–24 |
| Train, label 1 | 140 | 31 (22.14%) | 15.94 | 17 | 8–26 |
| Validation, label 0 | 32 | 27 (84.38%) | 16.66 | 16 | 11–24 |
| Validation, label 1 | 32 | 7 (21.88%) | 17.09 | 18 | 9–25 |

Training uses 280 messages in 70 groups and validation uses 64 in 16 groups. The 56 original held-out messages in 14 groups remain reserved for milestone 4. The separately authored challenge also remains reserved. It has 60 synthetic messages in 60 scenario groups, with 30 examples and 15 question-mark messages per label. The audit found zero exact or near matches against the original 400 rows, and zero internal candidates under the same lexical thresholds. This is a synthetic challenge authored separately from the original corpus by the assistant. Independent human annotation and FAQ overlap verification are pending.

For each validation message, we removed question marks where present or appended a question mark otherwise. Both models returned exactly the same 64 scores and decisions across the pairs. This verifies the direct preprocessing policy. Interrogative wording, lengths, topic cues and authoring style may still act as shortcuts.

## Training, early stopping and selection

The baseline uses TF-IDF word unigrams and bigrams with sublinear term frequency, no stop-word removal and a pattern that retains contractions. Fit vocabulary, inverse document frequency and L2 logistic regression on training text only. The model uses C = 1, LBFGS, at most 1,000 iterations and seed 42.

The frozen head uses seed 42, CPU deterministic operations, two Torch threads, dropout 0.2, batch size 16, AdamW at learning rate 0.001 and weight decay 0.01, and cross-entropy loss. Train and validation token maxima were 33 and 31 including special tokens. The preregistered length rule selected 40 tokens, with no truncation in either development split. The early-stopping rule gives up after five epochs without improving validation macro F1 at 0.50, with validation loss and the earliest epoch breaking ties. That reduces the chance of retaining a later checkpoint that only fits the training data better. This run reached the 30-epoch cap and restored epoch 30.

Grid thresholds range from 0.05 to 0.95 in steps of 0.05. Assign label 1 when its score meets or exceeds the threshold. The engineering gate requires validation recall of at least 85% and specificity of at least 70%. Recall reflects missed support signals and specificity reflects how often routine messages avoid an unnecessary support offer. Among eligible configurations, prioritize positive F2, macro F1, recall, specificity, proximity to 0.50, higher threshold and DistilBERT, in that order. Exclude always-positive and always-negative predictions. If no eligible configuration meets both targets, apply the remaining ordering to the best nondegenerate candidate and report a failed gate.

## Results

Both classifiers selected a 0.50 operating point. DistilBERT won by higher validation F2 and passed both targets.

| Model and split | Accuracy | Precision | Recall | F1 | F2 | Macro F1 | Specificity | FN / FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF, train | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0 / 0 |
| TF-IDF, validation | 89.06% | 83.78% | 96.88% | 89.86% | 93.94% | 89.00% | 81.25% | 1 / 6 |
| DistilBERT, train | 99.29% | 98.59% | 100.0% | 99.29% | 99.72% | 99.29% | 98.57% | 0 / 2 |
| DistilBERT, validation | 98.44% | 96.97% | 100.0% | 98.46% | 99.38% | 98.44% | 96.88% | 0 / 1 |

Train and validation have 140 and 32 examples per class respectively. Confusion matrices use true labels for rows and predicted labels for columns, with label 0 first. The validation matrices were `[[26, 6], [1, 31]]` and `[[31, 1], [0, 32]]`. Baseline train and validation log losses were 0.3972 and 0.4941. DistilBERT train and validation cross-entropies were 0.0623 and 0.0900. Logistic regression fitting took about 0.04 seconds. Frozen CPU feature extraction and head fitting took 4.99 and 0.45 seconds. The complete run through validation took 9.83 seconds. The aggregate JSON gives all thresholds, metrics, denominators and timings. Undefined metrics use JSON null.

The 16 validation groups are small, synthetic and used for both checkpoint and threshold selection. One decision changes validation accuracy by 1.56 percentage points. The high scores describe these examples. Held-out and challenge results and independent human annotation are still needed to assess robustness.

A future local DVC stage could depend on the frozen preparation artifacts, code, preregistration, and pinned snapshot hashes and emit private model outputs plus authorized aggregate metrics. Coordinate the stage with Ved and retain private inputs and weights outside public remotes.
