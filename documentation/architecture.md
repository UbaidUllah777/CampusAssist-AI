# CampusAssist AI system architecture

CampusAssist AI combines offline model development, reviewed FAQ content, and a local Streamlit app. The intent classifier and distress detector use separate classification heads on a pinned DistilBERT encoder. The FAQ engine uses TF-IDF for guided choices and a versioned lexical matcher for typed questions.

## Offline development and verification

```mermaid
flowchart TD
    HIST["Authorized historical FAQs"] --> CURATE["Curate intent examples"]
    HIST --> SOURCE["Check policies against official sources"]
    DISTRESS["Fictional distress scenarios"] --> DST_SPLIT["Validate and freeze distress groups"]
    CURATE --> INT_SPLIT["Validate and freeze intent groups"]
    INT_SPLIT --> INT_MODEL["Fit baselines and intent head"]
    DST_SPLIT --> DST_MODEL["Fit baselines and distress head"]
    INT_MODEL --> INT_EVAL["Select on validation and evaluate once on held-out groups"]
    DST_MODEL --> DST_EVAL["Evaluate distress and phrase safeguards on held-out groups"]
    SOURCE --> FAQ["Reviewed FAQ, decisions, and scope"]
    INT_EVAL --> VERIFY["Verify restored app assets with DVC"]
    DST_EVAL --> VERIFY
    FAQ --> VERIFY
    ENCODER["Pinned public encoder snapshot"] --> VERIFY
    VERIFY --> SMOKE["Exercise the Streamlit app with fictional inputs"]
```

The experiments keep linked examples in the same split and use development or validation data to choose cutoffs. Held-out scores are separate from the app smoke tests. See the [intent results](intent_classification.md), [FAQ evaluation](faq_evaluation.md), and [distress report](distress_final_report.md) for model performance, errors, and limitations.

## Local application

The menu checks the 12 approved IDs against the original retriever. The two original prompts are retained and additional guides use reviewed canonical wording. An answer must belong to the requested ID and have a valid official link before the question appears. Only categories with available guides are rendered. Menu construction does not run the intent or distress models.

```mermaid
flowchart TD
    Student["Student in Streamlit"] --> Emergency["Emergency help disclosure in the browser"]
    Student --> Menu["Available guided choices from the verified index"]
    Student --> Typed["Typed text"]
    Menu --> Resolve["Resolve stable approved ID and question"]
    Resolve -->|"Question resolved"| Input{"Usable request?"}
    Resolve -->|"Approved question unavailable"| Support
    Typed --> Input
    Input -->|"No"| Clarify["Ask for a specific student services question"]
    Input -->|"Yes"| Signals{"Urgency, distress, keyword or missing detector?"}
    Signals -->|"Support needed"| Support["Counselling and advisor links; urgent guidance as applicable"]
    Signals -->|"Continue"| Individual{"Individual administrative request?"}
    Individual -->|"Yes"| Advisor["Refer to a Student Success Advisor"]
    Individual -->|"No"| Intent{"Frozen intent inference available?"}
    Intent -->|"No"| Support
    Intent -->|"Typed request"| Lexical{"Normalize phrases and spelling. One stable FAQ ID covers the required action and topic?"}
    Lexical -->|"No"| Clarify
    Lexical -->|"Yes"| Scope{"Verified ID, current scope and official source?"}
    Scope -->|"Yes"| FAQ
    Scope -->|"No"| Clarify
    Scope -->|"Snapshot unavailable"| Support
    Intent -->|"Guided request"| Confidence{"Score ≥ 0.30 and expected intent?"}
    Confidence -->|"No"| Clarify
    Confidence -->|"Yes"| Retrieval["Original retrieval: ranking, similarity, margin, verified status, scope and freshness"]
    Retrieval -->|"Verified answer, exact ID and valid official source"| FAQ["Reviewed answer and official link"]
    Retrieval -->|"Low match"| Clarify
    Retrieval -->|"Blocked, missing or mismatched"| Advisor
    Retrieval -->|"Unavailable"| Support
    FAQ --> Display["Render reply and links in the active session"]
    Clarify --> Display
    Support --> Display
    Advisor --> Display
```

The distress threshold is **0.50**. The app checks urgent cues, keyword rules, model availability and requests for individual decisions before FAQ handling. Guided answers require the expected intent and original score threshold. Typed answers use the approved version 2 lexical vocabulary, with one stable FAQ ID covering the necessary action, topic and other meaningful terms. Unexpected qualifiers or multiple topics can prevent a match. Typed matching requires intent model availability and selects the answer using lexical evidence. Both paths enforce review age, restricted topics, personal scope, and applicable term limits.

Students choose whether to follow a source or support link. The browser disclosure works independently of model inference and chat state. Clear chat removes only the active conversation. Advisor booking requires a college account.

## Reproduce the running app

| Stage | What runs | What it produces |
| --- | --- | --- |
| `prepare_data`, `train_intent`, `evaluate_intent` | Historical intent stages. Frozen on the integration branch. | Approved fitted assets and evaluation evidence. |
| `verify_app_artifacts` | Validate the approved intent, FAQ, distress, and shared encoder files from their restored copies. | Local artifact verification results. |
| `smoke_app` | Exercise guided and typed requests, support, emergency access, and clearing the chat. | Local routing and interface check results. |

Use the [DVC guide](integration_dvc.md) for the restored integration commands and the isolated FAQ and distress workflows. See the [release review](release_review.md) for the fresh-checkout test and live demo. The [data contract](data_contract.md) describes the input schemas and inference return values.
