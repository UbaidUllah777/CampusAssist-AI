# CampusAssist AI system architecture

CampusAssist AI combines offline model development, reviewed FAQ content, and a local Streamlit app. The intent classifier and distress detector use separate classification heads on a pinned DistilBERT encoder. The FAQ retriever uses TF-IDF to find an answer in the approved knowledge base.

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

```mermaid
flowchart TD
    Student["Student in the browser"] --> Help["Emergency help"]
    Help --> Static["Approved support information in the browser"]
    Student --> Input["Streamlit input or guided question"]
    Input --> Distress["Distress head and phrase rules"]
    Distress -->|"Support signal or unavailable model"| Support["Approved support links"]
    Distress -->|"Continue"| Scope["Check individual requests and intent confidence"]
    Scope -->|"Individual, unclear, or typed request"| Clarify["Clarification or advisor link"]
    Scope -->|"Eligible guided question"| Retrieval["Check FAQ match, scope, and freshness"]
    Retrieval -->|"Verified"| FAQ["Answer with official source"]
    Retrieval -->|"Weak or outside scope"| Clarify
    FAQ --> Display["Show reply in the current session"]
    Clarify --> Display
    Support --> Display
```

The **Emergency help** control opens in the browser independently of the inference routes. A support signal takes priority over intent and FAQ matching. A guided FAQ answer requires an intent score that meets the **0.30** cutoff, topical agreement, and a currently verified source within the approved scope. A distress score at or above **0.50** or a matching support phrase can route to support. The scores are routing signals. The app runs inference locally, preserves only the current session's conversation, and leaves link opening to the user. General distress and unavailable-model routes offer counselling followed by Student Success Advisor booking. Urgent guidance and its link come first when relevant. Individual administrative requests use the advisor portal and disclose the college-account sign-in requirement.

## Reproduce the running app

| Stage | What runs | What it produces |
| --- | --- | --- |
| `prepare_data`, `train_intent`, `evaluate_intent` | Historical intent stages. Frozen on the integration branch. | Approved fitted assets and evaluation evidence. |
| `verify_app_artifacts` | Validate the approved intent, FAQ, distress, and shared encoder files from their restored copies. | Local artifact verification results. |
| `smoke_app` | Exercise guided and typed requests, support, emergency access, and clearing the chat. | Local routing and interface check results. |

Use the [DVC guide](integration_dvc.md) for the restored integration commands and the isolated FAQ and distress workflows. See the [release review](release_review.md) for the fresh-checkout test and live demo. The [data contract](data_contract.md) describes the input schemas and inference return values.
