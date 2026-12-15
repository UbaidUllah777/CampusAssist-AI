# CampusAssist AI team plan

- **Course** CSCN8010 – Foundations of Machine Learning Frameworks
- **Group** Final_Project_Group 2
- **Project** AI-Enhanced Self-Service Portal for Student Affairs: A Proof of Concept

Student Success Advisors receive frequent routine enquiries alongside complex cases that need human judgment. CampusAssist AI will answer common, supported student affairs questions from verified FAQs and offer a human support path for other cases. The prototype will use Hugging Face tokenization, a locally run DistilBERT intent classifier with a PyTorch head, a separate binary distress classifier, keyword rules, intent confidence checks, FAQ retrieval and a Streamlit interface. The scope excludes student account access, personalized policy decisions, paid inference APIs and permanent chat storage.

## Course requirements and grading

The project protocol calls for a working chatbot and simple GUI, embedded NLP, a pretrained language model with a deep learning classifier, a distress model and keyword-based escalation, a knowledge base grounded in FAQs and public policies, and a reproducible repository with dependencies, README and user manual. Its UI description includes text input, a response area, chat history and an always-visible emergency off-ramp. The rubric grades code quality, explanations, two dry runs and the final timed PowerPoint presentation and live demo, including a whole-system architecture diagram and understanding of the ML lifecycle across the team.

The professor's sample dialogue, hard-coded QA code, OpenAI example, classifier variants, framework suggestions and week-by-week schedule are illustrative. Sample contacts, links and policy statements are excluded from the knowledge base. The team selected DistilBERT, PyTorch, a traditional baseline, Streamlit, DVC, pytest, an executed final notebook and a GitHub Pages HTML report as its implementation and submission plan.

| Rubric criterion | Points | Evidence the team will prepare |
| --- | ---: | --- |
| Code quality | 12 | Modular entry points, validated data, deterministic splits and pipeline parameters, automated tests and a clean CPU setup. |
| Explanations | 12 | Executed notebook with EDA, baseline and transformer rationale, evaluation, error analysis and tradeoffs. Every member explains their component and its place in the ML lifecycle. |
| Dry Run 1 | 1 | Timed PowerPoint and demo covering the full architecture. Record gaps and assign fixes. |
| Dry Run 2 | 1 | Repeat the timed rehearsal using the integrated application and final artifacts. Verify all members' walkthroughs. |
| Final presentation | 4 | Timed PowerPoint with a complete diagram and demonstration of FAQ, uncertainty, distress escalation and the independent emergency control. |

## Ownership and acceptance

Paths below describe planned ownership. Each member adds and tests their files on their assigned branch. The shared schemas and failure behavior are defined in the [data and inference contracts](documentation/data_contract.md).

### Ubaid Ullah — Project Lead and ML Engineer

Branch `ubaid-intent-classification`. Owns the shared foundation and contracts, initial FAQ extraction and knowledge base, the final intent dataset, cleaning, validation, preprocessing, EDA and grouped train/validation/test splits. Owns the TF-IDF baseline, DistilBERT and PyTorch multiclass intent classifier, training, evaluation, saved artifacts, prediction interface and initial intent DVC stages.

- [x] Implement `src/data_preparation.py` and `src/preprocessing.py`. Build the 24-record historical FAQ seed, 153-row intent corpus and 24-row fallback set. Freeze group assignments, validate the rebuild and execute `01_data_preparation.ipynb`. Document the local handover in the [dataset guide](documentation/dataset_preparation.md).
- [x] Implement the TF-IDF and frozen DistilBERT models, CPU inference and validation threshold, and execute `02_intent_classification.ipynb`. Fit on frozen training rows and select on validation.
- [x] Save local model artifacts under `model/intent/`, publish aggregate validation metrics and figures, add intent tests, and execute `prepare_data` and `train_intent` in DVC. See the [intent guide](documentation/intent_classification.md).
- [x] Complete `evaluate_intent` and held-out intent and fallback evaluation with the already selected model and thresholds.
- [x] Prepare the tested local handover package, labels, API examples, verification commands, class support and error analysis. See the [team handover](documentation/team_handover.md).
- [x] Merge the completed foundation and intent pipeline through [PR #1](https://github.com/UbaidUllah777/CampusAssist-AI/pull/1).
- [x] Provide the local intent handover used for restored-artifact verification.
- [ ] Confirm approved access and verification for any remaining recipients.

Ubaid builds and verifies the intent pipeline from the supplied local sources and self-prepared examples. Koushik's subsequent source verification controls serving policy answers. It does not gate Ubaid's intent dataset, model training or held-out evaluation. Ubaid uses local fixtures to exercise the prediction contract independently of retrieval, distress and UI.

### Koushik Balne — Knowledge Base and Response Engine Engineer

Branch `koushik-data-preparation`. Reviews Ubaid's initial knowledge base, verifies historical answers against official sources, maintains provenance and eligibility scope, and implements FAQ matching and source-grounded responses for known, ambiguous and unsupported enquiries.

- [x] Build and validate the reviewed knowledge base and record source, scope, date, conflict, coverage and redistribution decisions for each canonical FAQ. [FAQ knowledge base](documentation/faq_knowledge_base.md)
- [ ] Complete contributor review of source decisions and redistribution scope.
- [x] Implement and test the local FAQ retrieval engine on the shared FAQ contract. [FAQ retrieval](documentation/faq_retrieval.md)
- [x] Complete grouped retrieval validation and held-out evaluation, document the coverage shortfall, and execute the FAQ component notebook. [FAQ evaluation](documentation/faq_evaluation.md)
- [x] Prepare and test restoration of the private local FAQ handover package.
- [x] Run a paired Phase 3B alias experiment and document the held-out safety shortfall and guided FAQ integration decision. [Phase 3B results](documentation/faq_retrieval_improvement.md)
- [x] Provide the original FAQ snapshot used by the integrated app.
- [ ] Confirm authorized transfer and recipient verification of the separate Phase 3B private evidence.

### Sukhchain Singh — Distress Detection Engineer

Branch `sukhchain-distress-detection`. Owns the separate labeled distress dataset, the trained binary detector, keyword escalation and human advisor fallback logic. Documents the distinction between support routing and clinical assessment.

- [x] Deliver the distress dataset, provenance, baseline and DistilBERT artifacts, escalation rules, support resources, tests, and executed `03_distress_detection.ipynb`.
- [x] Seal the two held-out evaluations and document metrics, errors, thresholds, and keyword safeguards.
- [x] Supply the private distress handover and public restoration instructions. The full restored audit passed using the authorized intent and fallback references.

### Ved Vishal Patel — Application and MLOps Engineer

Branch `ved-app-integration`. Owns Streamlit, session chat history, the independent emergency control, model and retrieval integration, the full DVC graph, end-to-end tests, the final user manual and reproducible deployment.

- [x] Deliver the Streamlit app, guided routing, session-only chat, release tests, and DVC verification and smoke stages for restored artifacts.
- [x] Validate FAQ source links, support and emergency routing, session separation, and Clear chat using automated checks and the local app.
- [x] Document the verified CPU setup, local demo, use of restored artifacts, and user workflow.
- [x] Complete integration review and merge [PR #4](https://github.com/UbaidUllah777/CampusAssist-AI/pull/4) into `main`.
- [x] Complete the independent Phase 3.1 release review of the application-stage LF lock and Clear chat correction on `ubaid-intent-classification`.
- [ ] Complete separately authorized fresh distress training and one-attempt evaluation when needed. Preserve the sealed results.

## Final group deliverables

Ubaid coordinates edits to the shared data contract, README, dependency list and plan during the foundation and intent phases. Component owners propose contract changes with affected callers before merging. Ved owns app integration and coordinates with Ubaid and Sukhchain on changes to their DVC stages. The [team workflow](documentation/team_workflow.md) covers reviews, branch sync and shared files.

- [x] Assemble and execute the [combined notebook](notebooks/04_final_project.ipynb) under Ubaid's scope using Koushik's FAQ evidence, Sukhchain's distress evidence and Ved's integration and reproducibility evidence. The notebook supports public aggregate analysis and live verification with the approved restored artifacts.
- [x] Complete independent technical review of the Phase 4 notebook at `57cb387`.
- [x] Complete independent review of the final notebook and documentation corrections and merge [PR #5](https://github.com/UbaidUllah777/CampusAssist-AI/pull/5).
- [x] Ubaid exports and verifies the [static HTML report](docs/index.html) from the approved notebook.
- [x] Merge the original report through [PR #6](https://github.com/UbaidUllah777/CampusAssist-AI/pull/6) and publish it on [GitHub Pages](https://ubaidullah777.github.io/CampusAssist-AI/).
- [x] Record the earlier guided-only correction and its browser checks as a checkpoint.
- [x] Restore typed academic answering from reviewed FAQ records, with conservative topic matching and the existing support priorities.
- [x] Ubaid manually accepted the corrected Streamlit textbox behavior. Independent review recalculated both functional evaluations and inspected the changes.
- [x] Refresh the live-routing notebook cells and local HTML export. Prepare the final live architecture, functional chart, verified screenshot and speaking points for presentation review.
- [x] Complete independent academic review of the corrected notebook, HTML report, documentation and presentation evidence.
- [ ] Prepare the final PowerPoint and include the reviewed whole-system architecture diagram. Ubaid explains intent and evaluation, Koushik presents source grounding, Sukhchain explains escalation and errors, and Ved presents app and DVC integration.
- [x] Present a progress update in class.
- [ ] Confirm and record completion of each formal rubric dry run separately.
- [ ] Deliver the live presentation with all four members explaining the system and ML lifecycle.
- [ ] Ubaid coordinates the final submission PDF, including the required links, and the final group review against the professor's rubric.

### Publication readiness

- [x] Record the earlier publication approvals of Ubaid Ullah, Koushik Balne, Sukhchain Singh, and Ved Vishal Patel for the report published through PR #6, as confirmed by Ubaid.
- [x] Record renewed publication clearance from all four contributors for the corrected application source, notebook, HTML report, documentation, architecture diagrams, aggregate evaluation results and sanitized screenshots, as confirmed by Ubaid on December 14, 2026.
- [ ] Record each contributor's walkthrough of their component, results and limitations. Follow up on Koushik's FAQ and source-verification walkthrough.
- [x] Record earlier redistribution permission for the project-written text, aggregate results, team charts and architecture diagrams, and sanitized initial-interface screenshot. The report links to official references and keeps restricted course materials, private data, model files and handovers local.

## Milestones

| Milestone | Scope for Ubaid | Proposed commit subject |
| --- | --- | --- |
| Phase 1 | Review the course materials, establish the repository, verify a CPU environment, document responsibility and integration contracts. | `chore: initialize project structure and reproducible environment` |
| Phase 2 | Curate FAQs, prepare and validate the intent dataset, complete EDA and freeze group splits. | `feat: build FAQ knowledge base and intent classification dataset` |
| Phase 3 | Implement baseline and DistilBERT classifiers, prediction and initial DVC pipeline. | `feat: implement reproducible DistilBERT intent classification pipeline` |
| Phase 4 | Evaluate, test, save artifacts and hand off to integration. | `test: evaluate intent classifier and finalize team handover` |

These subjects describe meaningful changes. The number of commits can follow the work. Later team milestones are component implementation, integrated app validation, two dry runs and final submission. The sample four-week schedule can guide sequencing after the team confirms deadlines.

- [x] Review the four local course files.
- [x] Establish the foundation structure, ownership and draft contracts.
- [x] Complete Phase 2 data extraction, curation, validation and EDA.
- [x] Complete Phase 3 training, validation, CPU inference and initial DVC orchestration.
- [x] Complete Phase 4 held-out evaluation and prepare the model handover.
- [x] Merge the intent pull request into `main`. [PR #1](https://github.com/UbaidUllah777/CampusAssist-AI/pull/1)
- [x] Merge FAQ and distress components through PR #2 and PR #3.
- [x] Complete the final PR #4 integration review and merge.
- [ ] Complete the final group deliverables listed above.

## Risks and limitations

- Historical documents may conflict, omit context or cover expired terms. Koushik verifies policy answers and support contacts before student-facing use.
- Sparse FAQ groups and generated language may inflate scores or leave labels without test support. Ubaid will report support and hold out groups. Sukhchain applies the same principles independently to distress data.
- Distress rules and classifiers can miss important language or escalate ordinary frustration. The app keeps the emergency action available independently and provides a human path.
- Public Git, DVC artifacts, notebooks and Pages can expose data. Review permission and outputs before publishing. No private student records, messages, credentials or supplied course documents belong in the public repository.
- CPU training time and access to local sources or artifacts can affect reproduction. Record the model revision, package versions and data hashes. Provide authorized artifact or rebuild instructions and rehearse the demo using prepared artifacts.
