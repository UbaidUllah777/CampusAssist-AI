# CampusAssist AI repository instructions

## Scope and branch ownership

Before edits, inspect the repository, `git status --short --branch`, the remote, this file, [TEAM_PLAN.md](TEAM_PLAN.md) and [the data contract](documentation/data_contract.md). Review the course protocol and rubric locally when needed. Confirm the authorized phase and ownership before changing implementation files. Ask before starting a new phase or implementing a component owned by another member unless the user already authorized that work.

- `ubaid-intent-classification` belongs to Ubaid Ullah for the shared foundation, initial FAQ and intent data, baseline, DistilBERT intent model, initial intent DVC stages, evaluation and handover.
- `koushik-data-preparation` belongs to Koushik Balne for FAQ source verification, provenance and retrieval.
- `sukhchain-distress-detection` belongs to Sukhchain Singh for distress data and classification, keyword rules and advisor escalation.
- `ved-app-integration` belongs to Ved Vishal Patel for Streamlit, end-to-end routing, independent emergency control, integrated DVC and the user manual.

The course project is a functional student affairs chatbot using NLP, a pretrained language model and deep learning, FAQ and policy grounding, escalation and a reproducible GUI. The team uses local DistilBERT, PyTorch, separate distress detection, Streamlit and DVC. Plan for the executed final notebook, public HTML report, full-system architecture diagram, two dry runs and final presentation and demo. Treat sample code, contacts and URLs in the protocol as examples.

## Implementation and validation

- Use small, modular Python entry points, clear names, type hints and concise docstrings. Use classes where state or reusable model boundaries justify them. Avoid speculative infrastructure, unnecessary dependencies and placeholder code.
- Use repository-relative paths and portable configuration. Keep Python dependencies in an isolated `.venv`, keep the global interpreter environment untouched and document tested versions and CPU operation.
- Validate datasets and provenance before training. Keep linked FAQs, scenarios and paraphrases within one split, record seeds and split assignments, and report label coverage gaps. Fit model components on training data, tune on validation and reserve test data for held-out evaluation.
- Compare the baseline and transformer on the same splits. Report class support, relevant metrics and representative errors. Test unit and integration behavior, schema validation, leakage prevention and fallback paths. Record only actual experiments, test outcomes and completed deliverables.
- Maintain the shared contract, plan, usage instructions and reports as features change. Review complete diffs, confirm ignored and staged paths and run `git diff --check` before a commit. Commit and push only with authorization, on the assigned branch. Never change another branch, force push or push directly to `main`. Track authorized DVC metadata and regenerate lock files from real runs.

## Privacy and safety

- Keep course materials, credentials, restricted sources, student records and raw messages out of public Git, DVC remotes and report exports. Review redistribution rights for derived datasets and provide local preparation steps when sharing is restricted.
- Keep student messages in memory for the active session only. Do not transmit them automatically or store them permanently. Use verified links for student-facing policy and support. Historical policy content requires current verification.
- Present distress detection as an aid for support routing. The UI must provide an independent emergency control that remains available regardless of predictions and model failures. Users control whether to contact human support.
