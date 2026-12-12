# CampusAssist AI

**AI-Enhanced Self-Service Portal for Student Affairs: A Proof of Concept**

CSCN8010 – Foundations of Machine Learning Frameworks · Final_Project_Group 2

CampusAssist AI is a local student affairs chatbot. It answers guided OSAP and tuition questions with verified sources and offers support links when a request needs human attention. The app runs on a CPU.

## Run CampusAssist

Follow the [user manual](documentation/user_manual.md) to set up the CPU environment, restore the approved local artifacts, and launch Streamlit. On Windows with the project environment ready, run this command and open the local URL it prints.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

The [system architecture](documentation/architecture.md) covers model development and live routing. The [DVC guide](documentation/integration_dvc.md) explains the reproducible checks. The [release review](documentation/release_review.md) includes the demo walkthrough and approved report export steps.

## Final project notebook

Open the [executed final notebook](notebooks/04_final_project.ipynb) for the whole-system architecture, frozen experiment results, live application demonstrations and rubric mapping. Run it with the project's Python 3.13.7 CPU kernel. The default `aggregate` mode regenerates the public tables and figures from tracked reports. After restoring the approved local artifacts, set `CAMPUSASSIST_NOTEBOOK_MODE=restored` before starting Jupyter to run the additional live checks. Both modes use frozen results. Restored mode also uses the approved fitted artifacts for functional probes. Neither mode trains a model or scores a held-out dataset.

## Final HTML report

[Open the exported report](docs/index.html) to browse the approved notebook results, architecture diagrams and application verification. You can open the file directly in a browser. It is a static report. Run the live Streamlit application locally using the [user manual](documentation/user_manual.md).

After the report pull request merges and GitHub Pages deployment succeeds, the expected address is [the CampusAssist AI Pages site](https://ubaidullah777.github.io/CampusAssist-AI/). The export is complete. Report merge and Pages deployment are pending.

## Project status

The application integration merged into `main` through [PR #4](https://github.com/UbaidUllah777/CampusAssist-AI/pull/4). The final notebook and the independently approved release corrections were merged through [PR #5](https://github.com/UbaidUllah777/CampusAssist-AI/pull/5). The [Phase 3.1 release correction](https://github.com/UbaidUllah777/CampusAssist-AI/commit/e1f1b4f3828c998add3e65dc3f8b3d6275ed04d1) aligns the application DVC stage locks with LF checkouts and fixes Clear chat hit targets and keyboard behavior. Report publication and course submission are tracked in the [team plan](TEAM_PLAN.md).

The app integrates the evaluated intent model, a reviewed FAQ snapshot, and the distress model with phrase safeguards. It keeps chat history in the current Streamlit session. **Emergency help** opens independently of the models. Guided questions can return a verified source. Typed requests receive clarification or support. Distress and unavailable-model responses offer both counselling and Student Success Advisor booking. Students sign in to the advisor portal with their college account.

The separate Phase 3B experiment increased correct supported retrieval from 10/42 to 23/42 on a fresh paired test. It also produced 3/48 unsafe acceptances and missed the held-out safety targets. The app uses the reviewed Phase 3 retriever with guided questions. [FAQ evaluation](documentation/faq_evaluation.md) · [Phase 3B results](documentation/faq_retrieval_improvement.md) · [Team handover](documentation/team_handover.md)

## Data and methodology

The Winter 2024 Registrar and Student Fees documents yielded 29 original entries and 24 canonical FAQs. The local intent corpus has 153 rows in 50 groups across six labels. Its frozen train, validation and test sets contain 108, 25 and 20 rows respectively. Another 24 fictional queries support separate fallback evaluation. The reviewed FAQ dataset is rebuilt locally from dated source decisions. [Executed notebook](notebooks/01_data_preparation.ipynb) · [Dataset guide](documentation/dataset_preparation.md) · [FAQ verification results](reports/metrics/faq_verification.json)

Phase 3 selected DistilBERT at **0.30** before the held-out evaluation. Phase 4 kept the selected model, cutoffs and seven independent intent test groups fixed. The corpus contains 130 synthetic rows out of 153.

| Model | Validation accuracy / macro F1 | Test accuracy / macro F1 | Test supported correct and accepted | Test unsupported rejected |
| --- | --- | --- | --- | --- |
| TF-IDF logistic regression | 0.640 / 0.555 | 0.650 / 0.708 | 5/20 | 11/12 |
| Frozen DistilBERT head | 0.720 / 0.629 | 0.450 / 0.449 | 7/20 | 9/12 |

The held-out ranking reversed. These are descriptive results from a small synthetic-heavy dataset. The model scores are uncalibrated. The app also checks reviewed FAQ sources, eligibility scope, and freshness before returning a guided answer. [Intent notebook](notebooks/02_intent_classification.ipynb) · [Held-out metrics](reports/metrics/intent_test.json)

The integration branch keeps the original intent stages frozen. Run `verify_app_artifacts` and `smoke_app` individually to verify the restored inputs, including the pinned encoder, and exercise the local app. Separate opt-in DVC templates cover FAQ rebuilding and distress preparation, training, and approved-artifact evaluation in disposable projects. DVC is the team's reproducibility tool. [DVC instructions](documentation/integration_dvc.md)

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
├── docs/                    Static HTML report and Pages files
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

Run `python -m pytest -q tests` for the regular tests. Follow the [release review](documentation/release_review.md#verify-a-fresh-checkout) to enable the real-artifact tests. The [user manual](documentation/user_manual.md#set-up-a-fresh-checkout-on-windows) lists the exact SciPy and tokenizers versions and the paths to restore.

## Team and collaboration

| Member | Primary contribution |
| --- | --- |
| Ubaid Ullah | Foundation, initial FAQ and intent data, intent models and DVC stages |
| Koushik Balne | Source verification, FAQ provenance and retrieval |
| Sukhchain Singh | Distress data, binary detector, keyword rules and advisor escalation |
| Ved Vishal Patel | Streamlit, integration, full DVC pipeline and deployment |

Work on the assigned branch, stage focused changes and open a reviewed pull request into `main` when authorized. See the [team plan](TEAM_PLAN.md) and [Git workflow](documentation/team_workflow.md).

## Privacy and safety

This academic prototype provides general guidance. Distress detection is a routing aid and has no clinical role. Keyword and model decisions can miss signs of distress or escalate routine frustration. The emergency control works independently. A student can choose whether to contact support. The app retains chat messages only in the current session.

Keep course materials, student records, credentials and restricted source text out of the public repository, DVC remotes and report exports. Assess redistribution permissions for derived data and use authorized examples in public artifacts. Use verified, current sources for answers and support links.

## References and acknowledgments

The project follows the CSCN8010 final project protocol and rubric. It uses the Conestoga College Office of the Registrar and Student Fees Winter 2024 FAQs as historical topic sources. The technical plan follows the [PyTorch installation guide](https://docs.pytorch.org/get-started/), the [Hugging Face Transformers installation guide](https://huggingface.co/docs/transformers/en/installation) and the [DVC documentation](https://dvc.org/doc).
