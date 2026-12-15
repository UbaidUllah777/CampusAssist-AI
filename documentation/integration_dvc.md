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
| `smoke_app` | Uses Streamlit's test runner and live routing to check guided FAQ source links, a typed timetable answer, abstention on a receipt request, support, emergency access, and clearing the conversation. |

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

The `integration` section in `params.yaml` selects the original required guided controls and the number of local CPU threads. The smoke stage exercises every available guided question and runs each time to check current freshness. The integration lock records the typed matcher as an app smoke dependency. The smoke report records the outcomes for supported and unsupported typed questions. The historical intent entries in the root lock retain their original bytes.

The reports contain check outcomes and topic keys. They are Git-ignored and use `cache: false` in DVC. Keep the reports, private handovers, restored inputs, chat text, and model files in the approved local workflow. The integration source code, pipeline definition, parameters, and generated lock metadata can be reviewed in Git.

The final academic verification reruns only the two integration entry points against the approved restored artifacts. A DVC status check expects `smoke_app` to be listed as always changed. The public notebook uses aggregate evidence, and the restored notebook runs live probes with the approved fitted artifacts.

## Line endings and historical locks

`.gitattributes` applies LF checkout to the affected integration dependencies and DVC metadata, including when Windows Git uses `core.autocrlf=true`. Use `git check-attr eol -- src/campusassist.css src/ui.py requirements.txt dvc.lock` to inspect the policy. The previous integration entries recorded CRLF hashes for 22 LF blobs. The corrected entries come from running both single-item stages with the LF inputs.

The three historical intent entries preserve their original hashes and lock bytes. Exact reproduction of those experiments still depends on the original worktree and authorized input bytes. Use the separate workflows below for frozen experiments. DVC normally lists `smoke_app` as `always changed` so each run rechecks current FAQ freshness.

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

`build_faq` calls `src.faq_knowledge_base build` and produces a new reviewed CSV and aggregate metrics in the disposable directory. `validate_faq` calls `src.faq_knowledge_base validate` and loads the original retriever to verify the decisions-bound scope. Compare the built CSV with the approved snapshot. Phase 3B aliases and historical FAQ replays are separate. The historical FAQ evaluator verifies exact Python source bytes. Its approved replay used the retriever from the archived public baseline at `30db64f2eeec24fd098dbae278ef63736547fab3` in a disposable checkout. Use the original pinned artifacts for any equivalent replay and keep the current application retriever in place.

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

To check the sealed experiment, use `python -m src.evaluate_distress verify` with the restored evaluation payload and approved inputs. Verification uses saved decisions. The isolated handover verifier also checks standalone inference on fictional smoke examples.

### Full distress handover from an empty checkout

In Phase 2, full isolated verification reached the escalation check and tried to load `model/distress/phase2/experiment_freeze.json` from the active checkout. That path is absent before restoration because the escalation configuration uses `src.distress_inference.ARTIFACT_DIR` even when full verification receives an isolated root.

From the repository root, pass the following script to the project's Python interpreter. Use the approved archive and a fresh stage inside its ignored parent. The verifier creates the minimal runtime directory it needs before the escalation check.

```python
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from src import distress_inference
from src.verify_distress_handover import verify_restoration

archive = Path("data/private/distress_handover/CampusAssist_Distress_Final_Handover.zip").resolve()
staging = archive.parent / f"restore-verification-{uuid4().hex}"
staged_runtime = staging / "runtime_only" / "model" / "distress" / "phase2"
with patch.object(distress_inference, "ARTIFACT_DIR", staged_runtime):
    result = verify_restoration(archive, staging, full=True)
print(result)
```

The adjustment applies to that Python process. The verifier still uses the pinned local encoder and the authorized frozen intent and fallback CSVs from the checkout. Phase 2 verified all 35 archive payloads, standalone inference, missing-model keyword fallback, and the full sealed experiment before copying the approved files. The original verifier and experimental fingerprints are preserved.
