# CampusAssist AI team handover

Ubaid Ullah's intent work is ready for independent review on `ubaid-intent-classification`. The pull request and merge follow that review. The integrated student-facing application and group deliverables are still in development.

## Completed intent work

- Repository foundation, data contracts, and team workflow.
- Historical FAQ extraction with 24 canonical records, 153 frozen intent examples, 24 fallback examples, and executed data preparation and EDA.
- Text-only TF-IDF logistic regression and a pretrained frozen DistilBERT encoder with a trainable six-class head.
- Validation-based model selection and fixed cutoffs, held-out intent and fallback results, and a reusable CPU inference interface.
- Local DVC pipeline, automated tests, aggregate figures, and an executed intent notebook. [Data preparation](dataset_preparation.md) · [Intent results](intent_classification.md) · [Intent notebook](../notebooks/02_intent_classification.ipynb)

## Environment and local inputs

The reference runtime is Windows x64 with CPython 3.13.7. The project uses an isolated `.venv` and PyTorch's CPU build. For a new Windows setup, create it with `py -3.13 -m venv .venv`, activate it, and use the CPU install instructions in the [README](../README.md).

| Area | Tested versions |
| --- | --- |
| Models | PyTorch 2.15.0+cpu, Transformers 4.57.6, huggingface-hub 0.36.2, safetensors 0.8.0 |
| Baseline and analysis | NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, pandas 3.1.2, Matplotlib 3.11.2 |
| Documents and tools | pypdf 7.2.0, DVC 3.67.1, pytest 9.2.0, PyYAML 6.0.4, JupyterLab 4.6.7, ipykernel 7.4.0, nbconvert 7.17.2, Streamlit 1.68.0 |

SciPy 1.18.1 is the exact version checked by the serialized baseline loader. Install it alongside the project requirements when setting up another environment. Phase 4 left `requirements.txt` unchanged to preserve the existing DVC training dependency and lock.

```bash
python -m pip install -r requirements.txt "scipy==1.18.1"
python -m src.train_intent fetch
python -m src.evaluate_intent verify
python -m dvc repro --single-item evaluate_intent
python -m dvc status
python -m dvc dag
python -m pytest -q
```

Obtain `RO_FAQ_Winter_2024.pdf` and `Student_Fees_FAQ_Winter_2024.pdf` through authorized course access and place them in `course_materials/` for DVC status and preparation. Use the approved private archive for curated inputs, split assignments, processed data and classifier artifacts. The fetch command retrieves only the public DistilBERT snapshot at `12040accade4e8a0f71eabdb258fecc2e7e948be`, under `.hf_cache/distilbert-base-uncased/`. Verification checks that snapshot's identity and file hashes. DVC status covers declared dependencies and outputs and requires the separate snapshot check.

`prepare_data` → `train_intent` → `evaluate_intent` is the local graph. The single-stage command re-evaluates the approved models when needed and leaves upstream stages alone. A full run that traverses training is a separate reproduction exercise. Use the approved archive for the reviewed fitted artifacts.

## Local package and restoration

The package is `data/private/phase4/phase4-handover.zip` (96,217 bytes). It contains the Phase 2 curated files and frozen split under `data/raw/local/phase2/`, three processed CSVs, source evidence and group assignments under `data/private/phase2/`, six intent artifacts under `model/intent/`, and the aggregate reports needed for verification. It contains `data/private/phase4/RESTORE.txt` and `data/private/phase4/handover_checksums.json` with a SHA-256 for every payload file. Local error analysis, the original PDFs, and the public pretrained weights are available separately through their documented paths or authorized source.

1. Obtain approval for an access-controlled transfer before sharing the archive. The trained baseline vocabulary can contain source-derived terms.
2. Start with a checkout of the reviewed branch. Extract the archive into the repository root, preserving its relative directories. Verify the packaged SHA-256 values before loading any model.
3. Set up the exact runtime and fetch the pinned snapshot. Run `python -m src.evaluate_intent verify` and check a fictional inference call.
4. To reproduce the held-out evaluation, use the single-stage DVC command above with the approved artifacts, course PDFs, and local cache paths.

From the extraction root, verify every bundled file before loading an artifact.

```bash
python -c "import hashlib, json; from pathlib import Path; checksums = json.loads(Path('data/private/phase4/handover_checksums.json').read_bytes()); assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected for name, expected in checksums.items()); print('Bundle checksums verified')"
```

The actual ZIP restoration was checked in an isolated directory and both restored models ran fictional inference against the existing verified snapshot. The held-out DVC stage ran in the development workspace. A fresh full pipeline retrain and setup on teammates' machines were outside that verification.

## Shared intent interface

```python
from src.inference import predict_intent

prediction = predict_intent("Where can I see the fee invoice for my mock enrolment?")
# {"intent": "tuition_payments", "score": 0.26132991909980774, "recommend_fallback": True}
empty = predict_intent(" ")
# {"intent": None, "score": None, "recommend_fallback": True}
```

- `intent` is the top label, or `None` for invalid input or unavailable inference.
- `score` is the model's top score in [0, 1], or `None`. It is uncalibrated and may be high for an unsupported question.
- `recommend_fallback` is true below the approved DistilBERT cutoff of 0.30 or when inference fails. A false value leaves verification and routing checks to the application.

The frozen order is `financial_aid_awards`, `tuition_payments`, `refunds_withdrawals`, `course_registration`, `timetable_access`, `student_portal_access`. The historical FAQ seed retains `student_records_requests` as a deferred topic because the source mainly provides one consent question and a form list. That topic is outside the six model outputs.

## Koushik Balne — `koushik-data-preparation`

Start with `data/processed/faq_seed.csv` and maintain its canonical IDs `faq-001` through `faq-024` in the verified knowledge base `data/processed/faq_kb.csv`. The schema is `faq_id`, `question`, `answer`, `intent`, `source_document`, `source_page`, `source_url`, `verification_status` and `verified_on`. Evidence and alternate source references are in `data/private/phase2/source_manifest.json`. The payment-schedule conflict is `faq-016` in both the seed and local manifest.

The reviewed dataset has 22 verified records, including the deferred student-records topic. The held-out fictional retrieval run served two correct FAQ answers out of 42 supported questions and withheld all 48 expected abstentions. Use the shared retrieval contract, serve the answer only for `matched`, and preserve clarification or authorized human support for abstentions. [FAQ contract](data_contract.md#faq-knowledge-base) · [FAQ evaluation](faq_evaluation.md)

The local `data/private/faq_verification/CampusAssist_FAQ_Phase3_Handover.zip` contains reviewed FAQ artifacts, frozen evaluation inputs and reports, restoration instructions and a checksum manifest. Restoration was tested separately using the approved Phase 3 source and the historical seed entry `data/processed/faq_seed.csv` from `data/private/phase4/phase4-handover.zip`. The package was prepared locally. Approved transfer and recipient access are pending.

The separate Phase 3B handover is `data/private/faq_verification/CampusAssist_FAQ_Phase3B_Handover.zip`. It adds the private alias inventory, frozen V2 settings and fresh evaluation with restoration instructions. Restore it alongside the original FAQ handover and the approved historical seed. The fresh paired test returned 23/42 correct supported answers for V2 versus 10/42 for the baseline. V2 accepted three unsupported queries and missed two safety targets. Ved should use guided verified FAQ navigation with fallback and keep free-text V2 in offline review. Koushik?s personal walkthrough and approved transfer are pending. [Phase 3B results and verification](faq_retrieval_improvement.md)

## Sukhchain Singh — `sukhchain-distress-detection`

Build the separate `data/processed/distress_dataset.csv` with `query_id`, `text`, `distress_label` (0 or 1), `example_origin`, `group_id` and `split`. Use approved de-identified or fictional text, keep scenario variants within one split, and freeze groups before testing. Report class support, precision, recall, F1 and the confusion matrix, especially missed support cases and unnecessary escalation.

Provide `detect_distress(text)` with `label`, `score`, `keyword_match` and `recommend_escalation`. A keyword override must work if classifier scores are unavailable. Treat outputs as routing signals. Offer verified, user-controlled support options. Store checkpoints under `model/distress/`, aggregate metrics under `reports/`, and experiments in `notebooks/03_distress_detection.ipynb`. Add tests for false positives, missed signals, keyword overrides and model failure. [Distress contract](data_contract.md#distress-dataset)

## Ved Vishal Patel — `ved-app-integration`

Integrate `src.inference.predict_intent` with the six `model/intent/` files and verified local snapshot. Route the explicit emergency control first, then distress or keyword escalation, then uncertain or failed intent or retrieval to clarification or human support. Serve an answer only for a verified FAQ match. Keep the emergency control accessible before input and during model outages. Keep chat history in the active Streamlit session, and avoid persistent raw messages, telemetry and automatic forwarding of conversations.

Extend the intent DVC graph after integrating the other components. Exercise normal FAQ matches, ambiguity, unsupported inputs, low scores, keyword override, missing artifacts, emergency control, and session isolation in end-to-end testing. Complete the user manual and contribute integration and reproduction evidence for the combined `04_final_project.ipynb` that Ubaid will assemble. Prepare the HTML report and full-system diagram after component integration. The team presentation and dry runs are still pending. [System architecture](architecture.md)
