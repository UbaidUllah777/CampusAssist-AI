# Reproduce the CampusAssist integration checks

Use the reviewed Python environment and restore the approved intent, FAQ, and distress handovers and the pinned DistilBERT snapshot from their team instructions. Keep the original file bytes, including line endings. The integration checks read the restored files in place and create two status reports under `data/private/integration/`.

```mermaid
flowchart TD
    Prepare[Prepare intent data] --> Train[Train intent models]
    Train --> Evaluate[Evaluate intent models]
    Prepare --> Verify[Verify restored app artifacts]
    Train --> Verify
    Inputs[Restored FAQ and distress artifacts] --> Verify
    Verify --> Smoke[Check app routing]
```

| Stage | What it checks |
| --- | --- |
| `verify_app_artifacts` | Compares the restored intent experiment with the approved freeze, rebuilds the FAQ index in memory to check the reviewed CSV and scope, and loads the verified distress runtime on CPU. |
| `smoke_app` | Uses Streamlit's test runner and the live routing code to check guided FAQ source links, free-text input, support, emergency access, and clearing the conversation. |

The three original intent stages are frozen on the integration branch. Their commands and historical lock entries are preserved. Reproducing their experiments requires a separate worktree with the approved training inputs and stage settings. Phase 3 uses their restored artifacts so the integration run can proceed without retraining.

Run the two integration stages in order with `--single-item`. DVC can still validate historical dependencies during graph traversal, even with frozen stages. Targeting each integration stage directly keeps the original course PDFs and full training recipes out of this restored-artifact workflow.

## Run on Windows

From the repository root, use the project virtual environment. DVC launches the stage commands as child processes, so this example temporarily puts the project interpreter first on the terminal's path.

```powershell
$campusAssistVenv = (Resolve-Path .\.venv\Scripts).Path
$campusAssistPreviousPath = $env:Path
try {
    $env:Path = "$campusAssistVenv;$campusAssistPreviousPath"
    .\.venv\Scripts\python.exe -m dvc dag
    .\.venv\Scripts\python.exe -m dvc repro --single-item verify_app_artifacts
    if ($LASTEXITCODE -ne 0) { throw "Restored artifact verification failed." }
    .\.venv\Scripts\python.exe -m dvc repro --single-item smoke_app
} finally {
    $env:Path = $campusAssistPreviousPath
}
```

On Linux, activate the verified virtual environment and run these commands from the repository root.

```bash
python -m dvc repro --single-item verify_app_artifacts &&
python -m dvc repro --single-item smoke_app
```

The `integration` section in `params.yaml` selects the guided questions exercised and the number of local CPU threads. The app smoke check runs each time so that it exercises the current FAQ freshness rules. If a previously approved FAQ has expired, the run fails and identifies its guided topic for source review.

The reports contain check outcomes and topic keys. They are Git-ignored and use `cache: false` in DVC. Keep the reports, private handovers, restored inputs, chat text, and model files in the approved local workflow. The integration source code, pipeline definition, parameters, and generated lock metadata can be reviewed in Git.
