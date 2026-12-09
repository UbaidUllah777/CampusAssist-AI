# Distress inference and support routing

Phase 3 exposes a local support-routing component for Ved's application. It combines the frozen Phase 2 binary classifier with independent phrase safeguards. The result describes whether to offer support. Classifier scores are uncalibrated and the rules have no clinical meaning. The current review configuration is **1.1**. The independent technical review prompted this revision before any held-out evaluation.

```mermaid
flowchart TD
    A[Application receives text or emergency action] --> E{Explicit emergency action?}
    E -->|Yes| U[Show independent emergency information]
    E -->|No| V{Usable text?}
    V -->|No| C[Ask for clarification]
    V -->|Yes| K[Scan the full original message for support phrases]
    K --> M[Try offline CPU distress scoring]
    M --> R{Keyword or positive model signal?}
    R -->|Yes| G[Offer human support]
    R -->|No| F{Scoring unavailable or case requires human judgement?}
    F -->|Yes| H[Offer support, clarification or an advisor as appropriate]
    F -->|No| Q[Continue guided verified FAQ navigation with existing safeguards]
```

The emergency action, FAQ branch and administrative referral in this diagram belong to the application. The Phase 3 code supplies the distress result and static resource templates.

## Use the component

```python
from src.escalation import detect_distress, get_urgent_support
from src.distress_support import RESOURCES, TEMPLATES

detect_distress("   ")
# {"label": None, "score": None, "keyword_match": False, "recommend_escalation": False}

detect_distress("I need someone to talk to right now. Everything has felt too much since this morning.")
# On the verified CPU smoke run:
# {"label": 1, "score": 0.9998700618743896, "keyword_match": True, "recommend_escalation": True}

advisor = RESOURCES["advisor"]
message = TEMPLATES["complex_administration"].message

# Once the application has handled any explicit emergency action:
result = detect_distress(student_text)
urgent = get_urgent_support(student_text)
# When urgent is present, display urgent.message and the RESOURCES keyed
# by urgent.resources alongside general human support.
```

| Field | Meaning |
| --- | --- |
| `label` | Integer 1 when the positive model score is at least 0.50, 0 when it is below 0.50, or `None` when input is invalid or scoring is unavailable |
| `score` | Finite positive-class model score in [0, 1], or `None` |
| `keyword_match` | Independent phrase safeguard result |
| `recommend_escalation` | Support recommendation according to the decision table |

| Model signal | Phrase match | Recommend support |
| --- | --- | --- |
| Positive | Yes | Yes |
| Positive | No | Yes |
| Negative | Yes | Yes |
| Negative | No | No |
| Unavailable with valid text | Yes | Yes |
| Unavailable with valid text | No | Yes |
| Invalid, blank or punctuation-only input | No | No. Show clarification and keep the independent emergency action available. |

A keyword override leaves the original model label and score intact. A valid message with unavailable scoring and no phrase match gets the service-unavailable template or a suitable human-support option. Preserve the distinction from a model or keyword distress signal.

The separate `src.escalation.get_urgent_support(text)` helper returns the static emergency-information template when the shared phrase matcher finds an `explicit_safety` or `trusted_person_safety` signal. Other messages return `None`. The helper works without the model or its dependencies. If it returns a template, display its crisis and emergency resources even if scoring failed or produced a negative result. General support can accompany them, and an advisor link alone is insufficient. This helper offers information for the user to act on. Ved's independently accessible emergency action remains available for all inputs.

## Runtime files and limits

The loader needs only the two approved files in `model/distress/phase2/` and the five files in the pinned public snapshot directory `.hf_cache/distilbert-base-uncased/12040accade4e8a0f71eabdb258fecc2e7e948be/`. The model files are `experiment_freeze.json` and `distilbert_head.safetensors`. The snapshot files are `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `vocab.txt`. Install the approved Python 3.13.7 runtime and the runtime package versions recorded in the Phase 3 freeze.

The runtime validates the approved Phase 2 manifest and head hashes, selected architecture, label order, preprocessing, threshold, token limit, package versions and every snapshot file. It loads the head strictly on CPU with the encoder and head in evaluation mode. The first valid request initializes lazily and concurrent first requests share a successful initialization. Later requests reuse it. Failed initialization remains retryable on a later request. Use a fresh application process after replacing a local bundle. The runtime requires no training or challenge corpus, provenance, FAQ data, intent head, baseline pickle or evaluation files.

The model uses the frozen Phase 2 preprocessing, replacing four question-mark variants with spaces and preserving words, negation and contractions. Messages above 8,192 characters bypass model initialization and still receive a full phrase scan. The tokenizer counts tokens without truncation. At more than 40 tokens including special tokens, the model declines scoring and the independent phrase result is retained. Valid overflow and all runtime failures offer human support through the table. The runtime does not download resources, contact anyone, log submitted messages or return error details.

## Phrase safeguards and referral criteria

The compact inventory covers explicit danger or self-harm concerns, credible safety concerns about a friend or classmate, inability to cope, strong hopelessness and direct personal requests for support. The matcher applies NFKC, case folding, normalized apostrophes and whitespace, and whole-phrase boundaries. A mention of class or an assignment leaves first-person support statements eligible. Speech attributed to an actor, a fictional line and explicitly hypothetical examples can suppress the matching span. Personal disclosures quoted to an advisor or counsellor and credible close-contact reports remain eligible. An ambiguous unattributed quote with an explicit safety phrase is treated conservatively unless contextual cues identify it as illustrative or reported by someone else. Contrast and explicit personal markers start a fresh span so a local negation or illustrative example does not suppress a later personal signal. Heuristic matching can miss unfamiliar wording, languages, ambiguous statements and mixed contexts. Phrase suppression does not override the trained classifier. In the CPU smoke run, a fictional negated statement received a positive model score even though the phrase safeguard correctly declined.

Refer complex cases to an advisor when a student requests a record-specific review, an exception to academic policy, a decision involving several offices, an individual eligibility ruling, an appeal or help choosing between consequential options. Use existing intent and FAQ uncertainty to offer clarification or human support where appropriate. Administrative complexity alone is separate from the binary distress signal. Keep students in control of booking or contacting anyone and avoid collecting student IDs or private records in chat.

Ved should preserve this order. Show the explicit emergency action first and keep it available for invalid input and failed services. Next offer support for positive model or phrase signals. Then handle unavailable or uncertain inference and complex requests. Continue to guided verified FAQ navigation only when appropriate, followed by clarification or human fallback. Present approved choices and links as user-controlled actions. Opening an external link must not append conversation text or identifiers. The emergency template is informational and independent of the model.

## Verified resources

Public sources checked December 9, 2026. The authenticated advisor booking calendar was outside the public verification scope.

| Resource | Access and purpose |
| --- | --- |
| Conestoga College Student Success Advisor | Registered students sign in with their college account at the Student Success Portal and use the advisor appointment option. [Portal](https://successportal.conestogac.on.ca/) · [College Library booking guidance](https://lib.conestogac.on.ca/cctechorientation/ccportals) · [College sign-in guidance](https://orientation.conestogac.on.ca/services) |
| Conestoga College counselling | Public page gives the booking email for use from a college account. Counselling is by appointment for enrolled students living in Ontario. Same-day appointments may be available. The portal page requires login. [Health and Wellness](https://studentsuccess.conestogac.on.ca/health-and-wellness) |
| Conestoga academic services | Public overview of academic learning resources. Some services require portal login. [Academic Guidance](https://studentsuccess.conestogac.on.ca/academic-guidance) |
| Suicide crisis support in Canada | Call or text 9-8-8 at any time. English and French support is available, and no login is required. [Public Health Agency of Canada](https://www.canada.ca/en/public-health/services/mental-health-services/mental-health-get-help.html) |
| Immediate assistance in Canada | Call 9-1-1 for immediate danger or urgent medical support. No login is required. [Public Health Agency of Canada](https://www.canada.ca/en/public-health/services/mental-health-services/mental-health-get-help.html) |

Use the advisor route for routine and complex student support. Use the emergency information for immediate danger and the crisis resource for suicide crisis support. The component does not contact either service automatically.

## Reproduce the validation

From the repository root using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.distress_data_preparation verify
.\.venv\Scripts\python.exe -m src.train_distress verify
.\.venv\Scripts\python.exe -m src.verify_distress_escalation smoke
$t = '.pytest_cache/phase3-' + [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m pytest -q --basetemp $t
.\.venv\Scripts\python.exe -m src.verify_distress_escalation verify
```

Experimental dataset and training verification are maintenance commands. The callable does not invoke them. The standalone smoke command uses only the Phase 3 fictional functional cases. The `verify` command targets `data/private/distress/phase3/escalation_freeze_v1_1.json` and authenticates the historical `escalation_freeze.json`. The `freeze` command builds the version 1.1 record from `runtime-smoke-v1.1.json`, `phase3-tests-v1.1.log`, and `tests-v1.1.log` in the ignored Phase 3 review directory. Each evidence file is hashed. The original 1.0 freeze and its development evidence remain archived separately. Both records are write-once. Neither the original held-out split nor the synthetic challenge was scored for this revision.
