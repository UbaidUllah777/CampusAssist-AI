# Team Git workflow

The repository is public. Start in your assigned branch and confirm the remote before making changes.

| Team member | Branch | Primary ownership |
| --- | --- | --- |
| Ubaid Ullah | `ubaid-intent-classification` | Foundation, initial FAQ data, intent data and models, initial intent DVC stages. |
| Koushik Balne | `koushik-data-preparation` | FAQ verification, provenance and retrieval. |
| Sukhchain Singh | `sukhchain-distress-detection` | Distress data and classifier, keyword rules and advisor escalation. |
| Ved Vishal Patel | `ved-app-integration` | Streamlit, integration, full DVC pipeline, user manual and reproduction. |

## Working on a branch

1. Review `git status --short --branch` and `git remote -v`. Check the [team plan](../TEAM_PLAN.md) for current scope and communicate before editing a shared file.
2. Keep changes focused. For example, a data preparation commit can include its validation and provenance updates. Stage explicit paths, review `git diff --cached` and `git diff --cached --check`, and check the staged file list for private files before committing.
3. Use a descriptive commit subject and retain the real author. Push your own branch with `git push origin <your-branch>`. Never push to `main` directly or force push team history.
4. When authorized, open a pull request from your branch to `main`. Explain the change, tests run, resulting artifacts, dependencies and data restrictions. Ask affected teammates to review contract changes. Keep the pull request focused and preserve meaningful commit history through an agreed merge policy.

## Synchronizing from main

With a clean working tree on your own branch, fetch and merge the remote main branch into it. Review and test the result before pushing your branch. Keep or commit any local work before synchronizing.

```bash
git status --short --branch
git fetch origin
git merge origin/main
```

Discuss conflicts with the file owner and rerun affected tests and reproduction steps. For DVC conflicts, reconcile stages and regenerate `dvc.lock` from legitimate runs. Avoid rewriting a branch others depend on. If your branch also advanced remotely, fetch and integrate that work before pushing.

## Coordinating shared changes

Ubaid coordinates `README.md`, `TEAM_PLAN.md`, `AGENTS.md`, `requirements.txt` and the shared data contract during foundation and intent work. Ved coordinates shared app and DVC files after the intent handoff. Koushik owns verified FAQ updates once the initial knowledge base is handed over. Sukhchain owns distress data preparation and detector outputs. For a schema or public interface change, agree on field types, fallback behavior and test fixtures with affected owners before changing callers. Use component notebooks for independent work and have Ubaid assemble the executed final notebook. Check the [ownership and handover plan](../TEAM_PLAN.md) before starting cross-component work.
