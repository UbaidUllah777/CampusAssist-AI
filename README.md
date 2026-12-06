# CampusAssist AI

**AI-Enhanced Self-Service Portal for Student Affairs: A Proof of Concept**

CSCN8010 – Foundations of Machine Learning Frameworks · Final_Project_Group 2

CampusAssist AI is a student affairs chatbot project. Student Success Advisors receive frequent routine enquiries alongside complex requests that need human attention. The prototype will answer supported questions from verified FAQs and offer an advisor path when it cannot help. It will use local models and run on a CPU without a paid inference API.

## Project status

Ubaid's intent component is complete through held-out evaluation and local handover and was merged in [PR #1](https://github.com/UbaidUllah777/CampusAssist-AI/pull/1). Koushik's FAQ component has a local reviewed knowledge base, an offline retriever and a frozen fictional evaluation. The held-out run retrieved 2 of 42 supported FAQs correctly and withheld all 48 expected abstentions. Distress detection, Streamlit, and the integrated notebook and report are pending. [FAQ knowledge base](documentation/faq_knowledge_base.md) · [FAQ retrieval and results](documentation/faq_evaluation.md) · [Team handover](documentation/team_handover.md) · [Team plan](TEAM_PLAN.md)

The separate Phase 3B experiment increased correct supported retrieval from 10/42 to 23/42 on a fresh paired test. It also produced 3/48 unsafe acceptances and missed the held-out safety targets. The demonstration recommendation is guided FAQ navigation with fallback. [Phase 3B results](documentation/faq_retrieval_improvement.md)

## Planned application

- Classify student intent using Hugging Face tokenization and a DistilBERT encoder with a PyTorch classifier head.
- Return a verified FAQ answer with an official source link. Ask for clarification or offer advisor support for uncertain, ambiguous, complex or unsupported enquiries.
- Offer support routing via a separate binary distress detector and keyword rules. Keep an emergency control visible even if the models are unavailable.
- Display the conversation in a Streamlit session with in-memory chat history.

```mermaid
flowchart TD
    A["Local FAQ documents"] --> B["Curate FAQ entries and prepare intent examples"]
    C["Separate distress examples"] --> D["Prepare distress dataset"]
    B --> E["Validate groups, train and evaluate intent"]
    D --> F["Validate groups, train and evaluate distress"]
    E --> G["Intent artifacts and metrics"]
    F --> H["Distress artifacts and metrics"]
    G --> I["DVC reproduction"]
    H --> I
    B --> J["Verify FAQs against official sources"]
    J --> I
    K["Student"] --> L["Streamlit chat and session history"]
    L --> M["NLP input processing"]
    M --> N["Intent prediction"]
    M --> O["Distress detection and keyword rules"]
    G --> N
    H --> O
    N --> P["Route by support signals, scope and confidence"]
    O --> P
    P -->|"Supported"| Q["FAQ matching"]
    J --> Q
    Q -->|"Verified match"| R["Answer with source"]
    Q -->|"Weak or missing match"| S["Clarify or offer advisor support"]
    P -->|"Uncertain or needs support"| S
    K --> T["Independent emergency control"]
    T --> U["Show verified emergency support options"]
    R --> L
    S --> L
    U --> L
```

## Data and methodology

The Winter 2024 Registrar and Student Fees documents yielded 29 original entries and 24 canonical FAQs. The local intent corpus has 153 rows in 50 groups across six labels. Its frozen train, validation and test sets contain 108, 25 and 20 rows respectively. Another 24 fictional queries support separate fallback evaluation. The reviewed FAQ dataset is rebuilt locally from dated source decisions. [Executed notebook](notebooks/01_data_preparation.ipynb) · [Dataset guide](documentation/dataset_preparation.md) · [FAQ verification results](reports/metrics/faq_verification.json)

Phase 3 selected DistilBERT at **0.30** before the held-out evaluation. Phase 4 kept the selected model, cutoffs and seven independent intent test groups fixed. The corpus contains 130 synthetic rows out of 153.

| Model | Validation accuracy / macro F1 | Test accuracy / macro F1 | Test supported correct and accepted | Test unsupported rejected |
| --- | --- | --- | --- | --- |
| TF-IDF logistic regression | 0.640 / 0.555 | 0.650 / 0.708 | 5/20 | 11/12 |
| Frozen DistilBERT head | 0.720 / 0.629 | 0.450 / 0.449 | 7/20 | 9/12 |

The held-out ranking reversed. These are descriptive results from a small synthetic-heavy dataset. The model scores are uncalibrated. The separate FAQ engine checks reviewed answers and safe routing remains an integration requirement. [Intent notebook](notebooks/02_intent_classification.ipynb) · [Held-out metrics](reports/metrics/intent_test.json)

The local DVC graph is `prepare_data` → `train_intent` → `evaluate_intent`. Phase 4 ran evaluation alone and the unchanged check skipped it. DVC reports the graph up to date. The pinned Hugging Face snapshot requires a separate integrity check. [Architecture](documentation/architecture.md)

| Purpose | Tools |
| --- | --- |
| NLP and models | Hugging Face Transformers, PyTorch, scikit-learn |
| Data and analysis | pypdf, NumPy, pandas, Matplotlib, PyYAML |
| User interface | Streamlit |
| Experiments and reporting | DVC, JupyterLab, IPython kernel, nbconvert |
| Automated validation | pytest |

## Repository

```text
CampusAssist-AI/
├── course_materials/        Local supplied documents (Git-ignored)
├── data/{raw,processed}/    Inputs and prepared datasets
├── model/{intent,distress}/ Model artifacts
├── src/                     Python modules
├── notebooks/               Analysis and final notebook
├── tests/                   Validation and integration tests
├── reports/{figures,metrics}/
├── documentation/          Architecture, contracts, workflow and manual
├── docs/                    Planned GitHub Pages report
├── README.md
├── TEAM_PLAN.md
├── AGENTS.md
├── requirements.txt
└── .gitignore
```

## Development setup

Start in the repository root. The reference interpreter is CPython 3.13.7, 64-bit. Create an isolated environment in one of the shells below.

**Windows Git Bash / UCRT64**

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If activation is restricted, use `.\.venv\Scripts\python.exe` in place of `python` in the installation and check commands.

**macOS or Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows and Linux, install the official CPU build before installing the other requirements. On Apple Silicon macOS, install the requirements directly to use the standard macOS PyTorch wheel.

```bash
# Windows and Linux only
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
```

```bash
python -m pip install -r requirements.txt
python --version
python -m pip --version
python -m pip check
python -c "import torch; print(torch.ones(2, device='cpu').sum().item()); print(torch.cuda.is_available())"
python -m dvc --version
python -m streamlit --version
python -m pytest --version
```

**Tested environment** Windows 10 Home x64, CPython 3.13.7 and pip 25.2. The interpreter and pip both resolved inside `.venv`, with system and user site-packages disabled. The pinned direct dependencies in `requirements.txt` passed `pip check`. IPython 9.19.1 was installed with the notebook tooling. PyTorch 2.15.0+cpu ran a tensor operation and reported CUDA unavailable.

Smoke checks covered PDF text extraction, Hugging Face tokenization and an untrained DistilBERT CPU forward pass, the Jupyter kernel and HTML export, and the DVC, Streamlit and pytest version commands. Git Bash activation worked on the reference machine. PowerShell blocked the activation script under its execution policy, and the direct interpreter command worked. Platform validation covered Windows x64. Linux setup requires an available official CPU wheel, and the macOS commands target Apple Silicon.

Run `python -m pytest -q` for the complete tests. With the approved local bundle, use `python -m src.train_intent fetch` for the public snapshot, `python -m src.evaluate_intent verify` for integrity checks, and `python -m dvc repro --single-item evaluate_intent` to evaluate the approved artifacts. The serialized baseline requires SciPy `1.18.1`. See the [intent implementation guide](documentation/intent_classification.md) and [team handover](documentation/team_handover.md) for setup and artifact restoration.

## Team and collaboration

| Member | Primary contribution |
| --- | --- |
| Ubaid Ullah | Foundation, initial FAQ and intent data, intent models and DVC stages |
| Koushik Balne | Source verification, FAQ provenance and retrieval |
| Sukhchain Singh | Distress data, binary detector, keyword rules and advisor escalation |
| Ved Vishal Patel | Streamlit, integration, full DVC pipeline and deployment |

Work on the assigned branch, stage focused changes and open a reviewed pull request into `main` when authorized. See the [team plan](TEAM_PLAN.md) and [Git workflow](documentation/team_workflow.md).

## Privacy and safety

This academic prototype provides general guidance. Distress detection is a routing aid and has no clinical role. Keyword and model decisions can miss signs of distress or escalate routine frustration. The emergency control will work independently. A student can choose whether to contact support. The app will neither permanently store chat messages nor send them on a student's behalf.

Keep course materials, student records, credentials and restricted source text out of the public repository, DVC remotes and report exports. Assess redistribution permissions for derived data and use authorized examples in public artifacts. Use verified, current sources for answers and support links.

## References and acknowledgments

The project follows the CSCN8010 final project protocol and rubric. It uses the Conestoga College Office of the Registrar and Student Fees Winter 2024 FAQs as historical topic sources. The technical plan follows the [PyTorch installation guide](https://docs.pytorch.org/get-started/), the [Hugging Face Transformers installation guide](https://huggingface.co/docs/transformers/en/installation) and the [DVC documentation](https://dvc.org/doc).
