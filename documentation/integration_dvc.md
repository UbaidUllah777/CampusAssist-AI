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

## Opt-in reproduction in disposable projects

The root pipeline and historical intent lock stay with the integration checkout. Each template below is activated by copying it as `dvc.yaml` into its own new directory with its own local DVC metadata. DVC is the team's reproducibility tool and a requirement for this PR. The supplied course protocol and rubric specify the project deliverables.

Use the verified venv and the same process PATH setup as above. Use PowerShell from the integration checkout. Choose one of `faq`, `distress-training`, or `distress-evaluation`. Repeat the setup with a new directory for each workflow.

```powershell
$repo = (Get-Location).Path
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
$mode = 'faq'
$work = Join-Path $repo ".pytest_cache/reproduction-$mode-$([guid]::NewGuid().ToString('N'))"
git check-ignore -q -- $work
if ($LASTEXITCODE -ne 0 -or (Test-Path -LiteralPath $work)) { throw 'Expected a fresh ignored directory' }
New-Item -ItemType Directory -Path $work | Out-Null
Copy-Item -LiteralPath "$repo/src" -Destination $work -Recurse
Copy-Item -LiteralPath "$repo/requirements.txt" -Destination $work
Copy-Item -LiteralPath "$repo/documentation/reproduction/$mode.yaml" -Destination "$work/dvc.yaml"
$previousPath = $env:Path
$previousSiteCache = $env:DVC_SITE_CACHE_DIR
$env:Path = "$(Split-Path -Parent $python);$previousPath"
$env:DVC_SITE_CACHE_DIR = Join-Path $work '.dvc-site-cache'
Push-Location $work
try {
    & $python -m dvc init --no-scm
    if ($LASTEXITCODE -ne 0) { throw 'Disposable DVC initialization failed' }
    # Copy the inputs for the selected workflow and run its commands from this directory.
} finally {
    Pop-Location
    $env:Path = $previousPath
    $env:DVC_SITE_CACHE_DIR = $previousSiteCache
}
```

Keep the `try` block open for the selected workflow's commands. Before running reproduction, confirm the working directory is the new project, all copied inputs are local files with no links back to the integration checkout, and the listed output paths are empty. Use the repository-relative paths in the selected template as the copy inventory. All declared outputs are non-cached and persistent, so DVC leaves existing output files in place and the underlying write-once checks can refuse reuse. Keep every generated lock, report, model, and prediction in the disposable project. Use no DVC remote.

### FAQ build and validation

Copy the authorized intent `data/processed/faq_seed.csv` and the original Phase 3 `decisions.json` and `retrieval_scope.json` to their documented paths. Verify those inputs against the reviewed FAQ freeze first. Leave the reviewed CSV and metrics outside the disposable project for comparison. Run:

```powershell
& $python -m dvc dag validate_faq
& $python -m dvc repro validate_faq
```

`build_faq` calls `src.faq_knowledge_base build` and produces a new reviewed CSV and aggregate metrics in the disposable directory. `validate_faq` calls `src.faq_knowledge_base validate` and loads the original retriever to verify the decisions-bound scope. Compare the built CSV with the approved snapshot. Phase 3B aliases and both historical FAQ replays remain outside this workflow.

### Fresh distress preparation and training

Copy the approved `scenarios.txt` and `challenge_source.txt`, the original intent and fallback CSVs, and the exact approved annotation guide. Provide the intent experiment freeze JSON and all five verified files at the pinned encoder revision in the template. Start without generated distress datasets, freezes, or model outputs. The build uses the original intent and fallback reference scope. Optional FAQ overlap review is a separate command for authorized copies of the relevant FAQ data.

```powershell
& $python -m dvc dag train_distress
& $python -m dvc repro preregister_distress
if ($LASTEXITCODE -ne 0) { throw 'Distress prerequisites did not reproduce' }
& $python -m dvc repro --dry train_distress
# Only for a separately authorized fresh fit with no existing model/distress/phase2 directory:
# & $python -m dvc repro train_distress
```

`prepare_distress` builds the dataset, annotation metadata, assignments, aggregate report and freeze. `prepare_distress_challenge` builds and freezes the separate challenge. `preregister_distress` checks both partitions and the pinned encoder, then writes the registration used by `train_distress`. The existing trainer writes to a new model directory. Fresh dataset and challenge bytes can agree with the archived inputs while the dataset freeze differs because the aggregate report records the separate optional audit scope. The approved scorer requires the originally sealed model bytes and runs separately from this training graph.

### Approved distress protocol, scoring, and sealed verification

Start a different disposable project for the evaluation template. Restore the approved dataset, split and challenge files and freezes, exact public sources and fixtures, approved phase-2 checkpoint directory and preregistration, both escalation freezes, intent and fallback overlap references, and pinned encoder. Follow the [distress handover](distress_handover.md) to verify the artifact set first. Use the frozen aggregate dataset report and annotation guide with the exact approved bytes. The template's dependencies enumerate the inputs. Supply the protected files from the reviewed code and approved handovers using their original paths.

For a protocol check or separately authorized one-attempt scoring run, leave the evaluation protocol, attempt log, checkpoints, predictions, output seals, error notes and aggregate final report out of this copy. Run:

```powershell
& $python -m dvc dag score_approved_distress
& $python -m dvc repro seal_distress_protocol
if ($LASTEXITCODE -ne 0) { throw 'Approved evaluation protocol could not be sealed' }
& $python -m dvc repro --dry score_approved_distress
# Only in a separate authorized one-attempt run with an empty evaluation output area:
# & $python -m dvc repro score_approved_distress
```

DVC dry runs do not create missing upstream files. Execute the safe prerequisite stages before dry-running the training or scoring target. The protocol stage checks the exact pinned evaluator inputs, approved model, thresholds, and rules. The scoring stage owns the attempt log, checkpoints, predictions, final metrics, and evaluation seal. Persistent outputs preserve the evaluator's refusal to start a second attempt. Preserve any failed attempt for review.

To check the already sealed experiment, use `python -m src.evaluate_distress verify` in a separate isolated copy with the sealed evaluation payload and approved inputs, or run the documented `src.verify_distress_handover --full` workflow. Verification uses saved decisions and produces no fresh held-out predictions.
