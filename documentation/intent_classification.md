# Intent classification and local reproduction

Phase 3 fits a text-only baseline and a CPU DistilBERT head. Both use the six frozen label IDs in the [data contract](data_contract.md). The trainer verifies the approved SHA-256 values of all three local CSVs and the frozen group assignments before exposing training or validation records to either model. Training uses 108 rows in 36 groups. Model validation uses 25 rows in seven groups. Fallback validation uses 12 rows in six groups. Final test examples enter integrity checks only. Phase 4 owns held-out predictions and evaluation.

## Models and actual run

The baseline fits TF-IDF unigrams and bigrams using sublinear term frequency, the shared text normalizer and lowercase text. Its multiclass logistic regression uses the L-BFGS solver, C = 1.0, seed 42 and at most 1,000 iterations. It fits the vocabulary, inverse-document frequency and classifier on training text alone.

The public pretrained encoder is [distilbert/distilbert-base-uncased at revision 12040accade4e8a0f71eabdb258fecc2e7e948be](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be). The tokenizer uses the same revision. The loader verifies the official safetensors SHA-256 and checks that each encoder weight loads. It uses standard loaders with remote code disabled. The 6-layer, 12-head encoder returns a 768-dimensional first-token representation, with padding masked by the tokenizer attention mask. A dropout and linear head maps that vector to six logits. There are **66,367,494 parameters**, of which **66,362,880 are frozen** and **4,614 are trainable**.

The head uses dropout 0.2, batch size 8, AdamW, learning rate 0.001, weight decay 0.01 and cross-entropy on raw logits. The trainer uses seed 42, two CPU threads and deterministic PyTorch operations. It caches representations for permitted rows in memory with encoder dropout disabled. The run finished after 11 of at most 20 epochs and restored epoch 7 by validation macro F1, with lower validation loss as the tiebreaker and patience of four epochs. The audit found maximum lengths of 30 for training, 25 for intent validation and 23 for fallback validation, including special tokens. The 64-token limit truncated none of these rows. Exact timing, model configuration, package versions and token summaries are in [validation metrics](../reports/metrics/intent_validation.json).

## Validation results

| Model | Train accuracy | Val. accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF logistic regression | 1.000 | 0.640 | 0.611 | 0.648 | 0.555 | 0.600 |
| Frozen DistilBERT head | 0.833 | 0.720 | 0.617 | 0.670 | 0.629 | 0.676 |

| Label | Support | Baseline P / R / F1 | DistilBERT P / R / F1 |
| --- | ---: | --- | --- |
| Financial aid and awards | 5 | .625 / 1.000 / .769 | .571 / .800 / .667 |
| Tuition payments | 3 | .375 / 1.000 / .545 | .667 / .667 / .667 |
| Refunds and withdrawals | 3 | .000 / .000 / .000 | .000 / .000 / .000 |
| Course registration | 3 | 1.000 / .333 / .500 | 1.000 / .667 / .800 |
| Timetable access | 9 | 1.000 / .556 / .714 | .800 / .889 / .842 |
| Student portal access | 2 | .667 / 1.000 / .800 | .667 / 1.000 / .800 |

DistilBERT had the higher validation macro F1, so it is the provisional model. The acceptance rule is top score ≥ 0.30. The cutoff maximizes the average of correct-and-accepted in-scope rate and unsupported rejection across a fixed 0.05 grid. Higher coverage and then higher threshold break ties. DistilBERT accepted 11/25 in-scope rows (44%), got 10/11 accepted rows correct (90.91%), correctly accepted 10/25 overall (40%), and rejected 14/25 (56%). It rejected 11/12 unsupported rows (91.67%), comprising 6/6 ambiguous and 5/6 out-of-scope rows. The baseline threshold was 0.25, with 9/25 in-scope rows accepted, 8/9 accepted rows correct, and 11/12 unsupported rows rejected. The [executed notebook](../notebooks/02_intent_classification.ipynb) shows learning curves, confusion matrices, model comparison and the cutoff tradeoff.

The scores are uncalibrated. At the selected cutoff the model still accepted an out-of-scope example, and both models missed every validation refund or withdrawal query. The corpus has 130 synthetic rows out of 153, with only seven independent intent groups in each held-out split. Verified FAQ matching and application routing remain necessary. These results describe the frozen validation rows and do not establish performance with student traffic.

## Rebuild and inference

Install the project requirements in the existing .venv and use the PDFs and approved private Phase 2 inputs in the [dataset guide](dataset_preparation.md). Fetch the public model once with network access. The fetch uses a plain-file snapshot directory under `.hf_cache/distilbert-base-uncased/`. Training and inference use that pinned local snapshot.

```bash
python -m src.train_intent fetch
python -m dvc repro
python -m dvc status
python -m dvc dag
python -m pytest -q
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/02_intent_classification.ipynb
python -m src.inference "Where can I see the fee invoice for my mock enrolment?"
```

`python -m src.train_intent train` runs the training stage directly after preparation. On a restricted Windows machine with a blocked DVC user cache, PowerShell can set `$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) '.dvc\tmp\site-cache'`. Make sure the .venv interpreter is first on PATH when running DVC so its stage commands use that interpreter. The complete suite passed 48 tests with fictional fixtures and a tiny local encoder for unit tests. The actual DVC training run used the official pretrained weights.

The callable `src.inference.predict_intent(text)` loads the selected local model once on CPU and reuses its tokenizer. It returns the intent, top-class score and fallback flag. Blank or invalid input, missing/incompatible artifacts and prediction errors return `{"intent": null, "score": null, "recommend_fallback": true}` without including sensitive inputs or paths. The CLI supports `--model baseline` or `--model distilbert` to inspect either artifact using its saved cutoff.

| File under `model/intent/` | Purpose |
| --- | --- |
| `tfidf_logreg.joblib` | Fitted TF-IDF and logistic regression pipeline for one string per query |
| `distilbert_head.safetensors` | Linear head weights and bias; reconstruct the encoder and tokenizer from the pinned cache |
| `intent_metadata.json` | Format, model and tokenizer revisions, runtime versions and artifact checksums |
| `intent_labels.json` | Frozen label IDs |
| `intent_training_config.json` | Exact training and tokenizer configuration |
| `intent_threshold.json` | Provisional model and the two validation-derived cutoffs |

Reloading both classifiers reproduced their validation class metrics and fallback counts. Use joblib only for project-generated artifacts from a trusted local run. The baseline vocabulary can contain terms derived from the local corpus. Keep the model artifacts, checkpoint cache, PDFs and row-level data local. The public repository carries DVC metadata and aggregate reports. A fresh clone needs the approved private Phase 2 bundle and the pinned public weights to reproduce the artifacts. The repository has no configured DVC remote.
