# CampusAssist AI user manual

CampusAssist AI is a local student affairs prototype. Ask about financial aid and awards, tuition payments, refunds and withdrawals, course registration, timetables, or Student Portal access. Matches to reviewed FAQs include a link to the official source. The menu offers 12 guided questions.

## Use the app

| Control | What happens |
| --- | --- |
| **Emergency help** | Opens emergency and crisis support information before you type anything. It stays available if the models fail. |
| **Guided questions** | Open a category and choose a reviewed question. When the checks pass, **Read the official source** opens the applicable official page. |
| **Type a message about student services** | Enter a question such as “How do I view my timetable?” or “How do I pay my tuition?” The app may ask you to clarify, offer a reviewed answer or show support options. |
| **Clear chat** | Removes the conversation and its source links from your session. |

Tab moves through the controls. Enter or Space activates a focused button or disclosure. **Clear chat** appears after the first conversation turn and clears only that session. Type refund, withdrawal and Student Portal questions directly. For a follow-up, name the topic again, such as “Where can I find the tuition refund form?”

For the timetable demo, type “how to check timetable” and open **Read the official source** after the answer. Questions about general admissions, initial course registration and downloading tuition receipts may receive clarification because the reviewed knowledge base has no applicable answer. The award, course change and elective procedures cover their documented scope.

Chat history stays in your current session. You choose whether to open a support link. General distress and unavailable-model responses offer **College counselling and wellness information** and **Book a Student Success Advisor appointment**. For individual administrative requests, the app shows the advisor option. Sign in with your college account when booking through the Student Success Portal. Keep student IDs, passwords, payment details, and personal records out of the chat.

## Set up a fresh checkout on Windows

Use CPython **3.13.7 x64** and a virtual environment. The commands below use `main` as the default checkout. Use the development branch while reviewing a release on that branch. The [executed notebook](../notebooks/04_final_project.ipynb) and [static academic report](../docs/index.html) document the independently reviewed release. Launch the interactive app locally through Streamlit.

```powershell
git clone --branch main https://github.com/UbaidUllah777/CampusAssist-AI.git
Set-Location CampusAssist-AI
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "scipy==1.18.1" "tokenizers==0.22.2"
.\.venv\Scripts\python.exe -m pip check
```

If the public encoder is absent, fetch its pinned snapshot once before the demo.

```powershell
.\.venv\Scripts\python.exe -m src.train_intent fetch
```

Obtain the approved handovers through the team's access-controlled workflow. Verify the archive and file checksums with the owner-provided manifests. Preserve the paths and file bytes when copying. Keep the artifacts local and use the tracked versions of the aggregate reports already in the checkout.

| Handover | Files to restore for the app and DVC checks |
| --- | --- |
| [Intent handover](team_handover.md#local-package-and-restoration) | The six files under `model/intent/`, the historical FAQ seed, the intent and fallback CSVs, the frozen split file, and the source manifest and group assignments under `data/private/phase2/`. |
| [Reviewed FAQ handover](faq_evaluation.md) | `data/processed/faq_kb.csv`, `data/private/faq_verification/decisions.json`, and `data/private/faq_verification/retrieval_scope.json` from the approved Phase 3 snapshot. |
| [Distress handover](distress_handover.md#minimum-runtime-restoration) | `model/distress/phase2/experiment_freeze.json` and `model/distress/phase2/distilbert_head.safetensors`. |

The [DVC guide](integration_dvc.md) shows how to verify the restored artifacts, run the app checks, and set up separate disposable DVC projects for reproduction. The reviewed CPU versions matter because the model manifests check compatibility at startup.

## Launch the app

Run this from the repository folder, then open [http://127.0.0.1:8501](http://127.0.0.1:8501) on the same computer.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

On Windows Git Bash, run:

```bash
./.venv/Scripts/python.exe -m streamlit run app.py --server.headless true
```

On Linux with the verified CPU environment active, use `python -m streamlit run app.py --server.headless true`. If port 8501 is already in use, add `--server.port 8502` and open the address printed in the terminal. Press **Ctrl+C** in the terminal to stop the app.

## Troubleshooting

| What you see | What to check |
| --- | --- |
| A guide is absent | Check that the reviewed FAQ, verification decisions and scope metadata are restored. The menu hides unavailable guides. Emergency help remains accessible and a request can offer human support while required artifacts are missing. |
| A guided question offers an advisor or asks you to clarify | Run `verify_app_artifacts` and `smoke_app` using the [DVC guide](integration_dvc.md). Restore a missing asset from its approved handover. If the FAQ verification has expired, ask the FAQ owner to review the source before the demo. |
| The app is slow on the first question | The CPU model loads the first time it is needed. Open **Emergency help** directly if you need the support information. |
| The terminal shows an environment or package error | Run the commands using the project's `.venv` interpreter and confirm Python 3.13.7 and the approved CPU dependencies. |

The prototype offers general guidance and support links. For a decision about your own eligibility, bill, or records, use the appropriate college service.
