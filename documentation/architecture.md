# System architecture

Phase 2 implemented offline FAQ extraction, group splitting and aggregate analysis. Phase 3 implemented the TF-IDF baseline, pretrained frozen DistilBERT with a trainable PyTorch head, validation-based selection and CPU intent inference. Phase 4 evaluated both approved artifacts on the frozen held-out groups and delivered the local handover. Verified retrieval, distress routing and the interface are planned.

## Offline development

```mermaid
flowchart LR
    A["Local historical FAQs"] --> B["Extract, normalize and record provenance"]
    V["Official policy sources"] --> C["Review FAQ accuracy and scope"]
    B --> C
    B --> D["Prepare intent examples"]
    E["Fictional or authorized distress examples"] --> F["Prepare distress dataset"]
    D --> G["Validate and freeze intent and fallback groups"]
    F --> H["Validate and group distress splits"]
    G --> I["Train TF-IDF baseline and DistilBERT intent head"]
    H --> J["Train binary distress detector"]
    I --> K["Validate intent and select model and threshold"]
    J --> L["Evaluate distress and escalation"]
    K --> M["Intent checkpoint, tokenizer, labels and threshold"]
    M --> T["Evaluate frozen intent and fallback test sets"]
    L --> N["Distress artifact, labels and threshold"]
    C --> O["Verified FAQ knowledge base"]
    K --> P["Metrics and figures"]
    T --> P
    L --> P
    M --> Q["DVC versioned artifacts and recorded stage outputs"]
    N --> Q
    O --> Q
    P --> Q
```

Intent preparation and model evaluation can proceed from historical topics with reviewed, labeled examples. FAQ policy verification is a separate release gate for retrieval. Keep independent train, validation and held-out test groups. Fit the traditional baseline and transformer on the same intent splits. Record a configuration seed and the Hugging Face model ID and revision, tokenizer settings, label order and artifact format. Evaluate with accuracy, macro F1, class-level precision and recall, confusion matrices and error analysis. Evaluate distress using positive-class recall and precision and document false negatives and false positives. Select abstention and classifier thresholds using validation data. Keep validation and test responsibilities separate from the user-facing retrieval evaluation.

## Online application

```mermaid
flowchart TD
    A["Student"] --> B["Streamlit input and session chat history"]
    A --> C["Always-visible emergency control"]
    C --> J["Show verified emergency support options"]
    B --> D["Validate text and prepare model inputs"]
    D --> E["Hugging Face tokenizer and DistilBERT intent model"]
    D --> F["Binary distress detector and keyword rules"]
    E --> G["Route by support signals, scope and confidence"]
    F --> G
    G -->|"Distress, complex query or unavailable model"| H["Show advisor or support option"]
    G -->|"Unclear or unsupported"| I["Clarify or offer advisor"]
    G -->|"Confident and supported"| K["Match a verified FAQ"]
    K -->|"Verified match"| L["Answer with source"]
    K -->|"Weak, missing or unverified match"| I
    H --> M["Display response in Streamlit"]
    I --> M
    J --> M
    L --> M
    M --> B
```

The explicit emergency action is available before text submission and when models fail to initialize. Keyword matches can escalate even when the binary model is unavailable. A user may choose to open a verified support link. The app does not automatically send their message or retain it beyond the session. The binary model supports routing decisions and carries no clinical meaning. See the [data and inference contracts](data_contract.md) for return values and fallback order.

## DVC pipeline

The working graph is `prepare_data` → `train_intent` → `evaluate_intent`. Evaluation also reads the frozen datasets directly from preparation. Phase 4 ran evaluation alone against the Phase 3 artifacts, preserved both upstream lock entries and confirmed the unchanged evaluation is skipped. Ved will integrate the distress and application stages. The [intent guide](intent_classification.md) and [team handover](team_handover.md) describe the inputs and local artifacts.

| Stage | Stage inputs | Parameters to track | Outputs and metrics |
| --- | --- | --- | --- |
| `prepare_data` | Authorized local PDFs, curated inputs, frozen split recipe, preparation code | Seed, split targets, grouping and label configuration | Historical FAQ seed, intent and fallback CSVs, provenance, group assignments and aggregate metrics |
| `train_intent` | Frozen processed data, split metadata, training code and pinned pretrained snapshot | Model ID and revision, token limit, seed, learning rate, epochs and batch size | Baseline pipeline and transformer head under `model/intent/`, local model metadata, aggregate history and validation metrics |
| `evaluate_intent` | Approved saved artifacts, frozen held-out rows, experiment manifest and validation report | Fixed model selection, thresholds and label order | Aggregate held-out metrics and confusion matrices, plus local row-level error analysis |
| `train_distress` | Validated separate distress CSV and detector training code | Model and feature settings, seed, class weights or training hyperparameters | Model and label map under `model/distress/` |
| `evaluate_distress` | Distress model, evaluation code and fixed validation and test rows | Validation threshold selection and metric configuration | Distress metric JSON, support, confusion matrix and error summary |

The app will consume Koushik's separately maintained reviewed FAQ dataset. The preparation stage writes the historical seed. Private outputs stay in the local cache and public aggregate JSON files are noncached metrics. Use `python -m src.evaluate_intent verify` to check the approved artifacts and the external snapshot. DVC status cannot check the snapshot because the public model files are an external prerequisite. Use `dvc repro --single-item evaluate_intent` for the reviewed artifacts. Shared remote storage requires separate authorization and redistribution review.
