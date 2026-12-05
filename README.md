# CampusAssist AI

**AI-Enhanced Self-Service Portal for Student Affairs: A Proof of Concept**

CSCN8010 – Foundations of Machine Learning Frameworks · Final_Project_Group 2

CampusAssist AI is a student affairs chatbot project. Student Success Advisors receive frequent routine enquiries alongside complex requests that need human attention. The prototype will answer supported questions from verified FAQs and offer an advisor path when it cannot help. It will use local models and run on a CPU without a paid inference API.

## Project status

Phase 3 trains the TF-IDF baseline and frozen DistilBERT intent head on CPU through DVC. Validation macro F1 was 0.555 for the baseline and 0.629 for DistilBERT, which is the provisional intent model. Held-out evaluation, verified FAQ retrieval, distress detection and Streamlit are planned. See the [intent implementation guide](documentation/intent_classification.md) and [team plan](TEAM_PLAN.md).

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

The Winter 2024 Registrar and Student Fees documents yielded 29 original entries and 24 canonical FAQs. The local intent corpus has 153 rows in 50 groups across six labels. Its frozen train, validation and test sets contain 108, 25 and 20 rows respectively. Another 24 fictional queries support separate fallback evaluation. The historical answers require current verification before serving. See the [executed notebook](notebooks/01_data_preparation.ipynb), [summary metrics](reports/metrics/data_preparation.json) and [dataset guide](documentation/dataset_preparation.md).

The two intent models use the same frozen training and validation groups. Validation selected the checkpoint, provisional model and fallback threshold. The corpus includes 130 synthetic rows out of 153, and intent validation and test each represent seven independent groups. The Phase 3 scores describe this validation split. Final test predictions and performance are reserved for Phase 4.

DVC runs `prepare_data` then `train_intent` using approved local inputs and the pinned DistilBERT snapshot. The final `evaluate_intent` stage and the distress stages are planned. Trained artifacts and private inputs stay local. See the [architecture](documentation/architecture.md).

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

Run `python -m pytest -q` for the complete tests. To train locally, obtain the original PDFs and approved Phase 2 bundle, run `python -m src.train_intent fetch` once for the public pretrained checkpoint, and run `python -m dvc repro`. The [dataset guide](documentation/dataset_preparation.md) and [intent implementation guide](documentation/intent_classification.md) describe the inputs, commands and local artifacts. The [user manual](documentation/user_manual.md) describes the planned app experience.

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
