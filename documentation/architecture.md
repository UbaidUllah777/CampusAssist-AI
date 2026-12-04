# System architecture

This is the planned design for the CampusAssist AI proof of concept. A local DistilBERT encoder and PyTorch classification head predict the intent. A separate binary detector and keyword rules inform support routing. The application retrieves a verified FAQ and its source when the question is supported.

## Offline development

```mermaid
flowchart LR
    A["Local historical FAQs"] --> B["Extract, normalize and record provenance"]
    V["Official policy sources"] --> C["Review FAQ accuracy and scope"]
    B --> C
    B --> D["Prepare intent examples"]
    E["Fictional or authorized distress examples"] --> F["Prepare distress dataset"]
    D --> G["Validate and group intent splits"]
    F --> H["Validate and group distress splits"]
    G --> I["Train TF-IDF baseline and DistilBERT intent head"]
    H --> J["Train binary distress detector"]
    I --> K["Evaluate intent and fallback"]
    J --> L["Evaluate distress and escalation"]
    K --> M["Intent checkpoint, tokenizer, labels and threshold"]
    L --> N["Distress artifact, labels and threshold"]
    C --> O["Verified FAQ knowledge base"]
    K --> P["Metrics and figures"]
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

## Planned DVC pipeline

Ubaid will create the working intent stages during the implementation phase. Ved will integrate the distress stages and verify a fresh rebuild. Stage commands, `params.yaml`, `dvc.yaml` and the generated `dvc.lock` will be added as the code and outputs become available.

| Stage | Stage inputs | Parameters to track | Outputs and metrics |
| --- | --- | --- | --- |
| `prepare_data` | Local authorized source PDFs, curated examples, prep code and label rules | Seed, split targets, grouping and label configuration | Historical FAQ seed CSV, intent CSV and provenance and split summaries |
| `train_intent` | Processed intent dataset, tokenizer and training code | Model ID and revision, token limit, seed, learning rate, epochs and batch size | Baseline artifact and transformer checkpoint, tokenizer and label map under `model/intent/` |
| `evaluate_intent` | Intent artifacts, evaluation code and fixed validation and test rows | Validation threshold selection and metric configuration | Intent metric JSON, per-label report, confusion matrix and fallback results |
| `train_distress` | Validated separate distress CSV and detector training code | Model and feature settings, seed, class weights or training hyperparameters | Model and label map under `model/distress/` |
| `evaluate_distress` | Distress model, evaluation code and fixed validation and test rows | Validation threshold selection and metric configuration | Distress metric JSON, support, confusion matrix and error summary |

Use versioned inputs or dataset hashes and track the relevant code, params and outputs in DVC. The app consumes Koushik's separately maintained reviewed FAQ dataset. An intent rebuild only writes the historical seed. Declare generated checkpoint files or subdirectories as DVC outputs so tracked placeholders stay outside those outputs. Commit the stage metadata or standalone `.dvc` pointers outside ignored output directories. Keep small authorized evaluation figures and metric files available in Git where appropriate, including noncached DVC outputs. Configure shared storage only with approval and confirmed redistribution permission. A clean clone will be able to pull approved artifacts if a remote is configured. Otherwise, teammates will provide the required local files, install the environment and run `dvc repro` once implemented. Keep the authorized inputs and model revision available for offline or restricted settings.
