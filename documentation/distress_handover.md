# Distress component handover

Ved owns application routing and the interface. Ubaid can incorporate the executed component notebook into the team notebook using the aggregate reports and figures. The private handover ZIP must travel through an approved access-controlled channel.

## Application contract

```python
from src.escalation import detect_distress, get_urgent_support
from src.distress_support import RESOURCES, TEMPLATES
```

`detect_distress(text)` returns `label` (0, 1 or `None`), `score` (positive-class float or `None`), `keyword_match` and `recommend_escalation` (booleans). The rule is inclusive at 0.50. A phrase override preserves the original classifier label. A valid message with no available score conservatively recommends human support. Blank, invalid and punctuation-only inputs yield no score and can receive clarification. The model declines inputs above 8,192 characters or 40 tokens including special tokens. The phrase matcher still scans the full original text.

1. Honor an explicit emergency action first. Keep that action available even if input is blank or services are down.
2. Evaluate `detect_distress` and `get_urgent_support`. Offer general support for a model or phrase signal. Display urgent information alongside support when the helper returns a template, including when the model is unavailable or negative.
3. For valid text with unavailable scoring and no phrase match, use the service-unavailable support route. Personal decisions, records, exceptions and appeals can need an advisor even when the distress label is 0.
4. Apply existing intent and FAQ verification and uncertainty safeguards before offering a guided answer. Otherwise clarify or offer a human contact option.

Render `TEMPLATES["general_distress"]`, `TEMPLATES["complex_administration"]` and `TEMPLATES["service_unavailable"]` as appropriate. The emergency control can use `TEMPLATES["emergency_information"]` independently. Resolve template resource keys through `RESOURCES`. Show the college login prerequisite for the advisor portal. Let students decide whether to open links or contact a service. Keep chat only in the active session and never transmit, prefill or log messages or identifiers.

## Minimum runtime restoration

Use the verified Windows x64 CPython 3.13.7 virtual environment. The approved runtime pins are Torch 2.15.0+cpu, Transformers 4.57.6, huggingface-hub 0.36.2, tokenizers 0.22.2, safetensors 0.8.0, NumPy 2.5.5, scikit-learn 1.9.1, SciPy 1.18.1 and joblib 1.6.0. The runtime uses local files and does not deserialize the Logistic Regression pipeline.

Restore these two private files using the archive checksum manifest.

| File | Approved SHA-256 |
| --- | --- |
| `model/distress/phase2/experiment_freeze.json` | `c36a4369f1d01f3be7480a4dae61bd94d74ecd1126d046d51f4030a91ecee234` |
| `model/distress/phase2/distilbert_head.safetensors` | `3d789962d70abe48b5982476e0cfd169b9938685b768fd37d78c28f9e754c253` |

Obtain the public pinned snapshot from the existing official workflow, separately from student requests.

```powershell
.\.venv\Scripts\python.exe -m src.train_intent fetch
```

The snapshot path is `.hf_cache/distilbert-base-uncased/12040accade4e8a0f71eabdb258fecc2e7e948be/`.

| Snapshot file | Approved SHA-256 |
| --- | --- |
| `config.json` | `69c94b0222d5d1f4b0ad027ca7416cdafb98378cbbb8305d0bf47c9365c60c83` |
| `model.safetensors` | `5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063` |
| `tokenizer.json` | `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| `tokenizer_config.json` | `a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10` |
| `vocab.txt` | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |

Initialization is lazy and caches a successful CPU load per process. Failed requests retain keyword-only fallback and retry initialization on a later request. Restart the process after replacing a local bundle. Training data, evaluation files, the intent head and FAQ data are unnecessary for standalone runtime restoration.

## Full experimental restoration and future DVC stages

Restore to an isolated checkout matching the reviewed source. Verify ZIP paths and every SHA-256 before copying. The full evidence also needs the authorized original intent and fallback reference CSVs used by the frozen overlap audit. Obtain those separately through the team. To reproduce the experiment **as approved**, use the archived fitted artifacts. A fresh fit can match the methodology without producing identical serialized bytes. Only deserialize the Logistic Regression artifact from a trusted local handover authenticated by the approved manifest.

| Proposed stage | Command in the project venv | Inputs and outputs |
| --- | --- | --- |
| Distress preparation | `python -m src.distress_data_preparation build` | Private fictional source, annotation guide, approved overlap references and preparation code produce the CSV, provenance, grouped assignments and aggregate report. |
| Distress training in a fresh isolated checkout | `python -m src.distress_challenge`, `python -m src.train_distress preregister`, then `python -m src.train_distress train` | Frozen dataset and challenge, training code and verified local snapshot produce the two private fitted models and experiment manifest. Use an empty model output directory. |
| Frozen distress evaluation | `python -m src.evaluate_distress verify` for restored evidence. In a separately authorized fresh run use `python -m src.evaluate_distress protocol` then `python -m src.evaluate_distress evaluate`. | Both frozen partitions, both trained models, both escalation freezes and source produce the private predictions, evaluation seal and aggregate metrics. Do not overwrite the approved results. |

After restoring new FAQ artifacts, run `python -m src.distress_data_preparation audit-optional`. It writes a separate frozen-snapshot audit and leaves historical results intact. Exact or near candidates require integration review. A full integrated DVC run was outside this milestone. Private outputs require authorized local cache management. Git CRLF checkout can cause byte-level mismatches against locked DVC digests. Preserve approved bytes and check line endings in a separate authorized checkout.

Use `python -m src.distress_data_preparation verify`, `python -m src.train_distress verify`, `python -m src.verify_distress_escalation verify` and `python -m src.evaluate_distress verify` to check the frozen experiment. These maintenance commands are separate from application inference.
