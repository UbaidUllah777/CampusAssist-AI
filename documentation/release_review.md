# CampusAssist AI release review

The local Streamlit app is the live demo. The team can use this guide to rehearse the application, verify a fresh checkout, and prepare the public report after the combined notebook is approved.

## Verify a fresh checkout

1. Follow the [user manual](user_manual.md#set-up-a-fresh-checkout-on-windows) to set up the CPU environment and restore the approved assets.
2. Run `verify_app_artifacts` and `smoke_app` in order using the [DVC guide](integration_dvc.md). These checks use the frozen assets and save only outcomes in the Git-ignored integration reports.
3. Run the full suite with the real-artifact checks enabled. With the flag unset, the regular suite can run without private assets.

```powershell
$campusAssistPreviousChecks = $env:CAMPUSASSIST_RELEASE_CHECKS
try {
    $env:CAMPUSASSIST_RELEASE_CHECKS = "1"
    .\.venv\Scripts\python.exe -m pytest -q tests
} finally {
    $env:CAMPUSASSIST_RELEASE_CHECKS = $campusAssistPreviousChecks
}
```

On Linux, run `CAMPUSASSIST_RELEASE_CHECKS=1 python -m pytest -q tests` in the verified environment. The release tests exercise both official FAQ links, free-text referral, the ordered counselling and advisor links and sign-in note for fictional distress, separate sessions, and the emergency control after clearing a chat.

## Integration evidence

| Check | Result in the Phase 4 Linux checkout |
| --- | --- |
| Fresh clone without private assets | The app opened and showed Emergency help. A guided request offered an approved support option. |
| Verified restoration and DVC | The three component handovers and the pinned encoder passed verification. Both integration stages ran, and the historical DVC stage entries matched the published lock. |
| Regression and release tests | 444 passed with the seven real-artifact cases enabled. |
| Live Chromium demo | Both guided questions showed official sources. The emergency control worked by keyboard and fit the mobile viewport. Clear chat removed the transcript, and a fresh browser session started empty. |

An ambiguous fictional prompt was routed to counselling during testing. The support checks intentionally allow referral for ambiguous wording. The detector's output is a prompt to offer information and cannot determine what a student needs.

### PR #4 correction validation on Windows

- The real-artifact suite completed with 444 passed, including all seven opt-in release checks. The root restored-artifact and app smoke stages passed.
- In disposable DVC projects, the original FAQ build and validation passed and the rebuilt CSV matched the approved runtime bytes. Fresh distress preparation, challenge creation, and preregistration ran. The fresh dataset, assignments, and challenge CSV matched the historical bytes. The fresh registration tracks a new dataset freeze digest because the fresh aggregate summary records optional FAQ overlap review as separate.
- The approved distress protocol reproduced byte for byte in a separate copy. The sealed evaluation verified from saved decisions. Training and scoring targets passed DVC dry runs after their prerequisites were generated. Fresh training, held-out scoring, and both historical FAQ replays remain deferred.

## Rehearse the live demo

Use the local app, fictional examples, and the [full-system diagrams](architecture.md). Run the checks before each timed team rehearsal.

| Action | What to show | What it demonstrates |
| --- | --- | --- |
| Open **Emergency help** before entering text | Emergency support appears immediately. | The browser can show the approved information without invoking the models. |
| Choose the OSAP and tuition buttons | Each verified answer has an official source link. | Intent, support, and source checks all run before the app returns a guided answer. |
| Type `Where can I download my tuition receipt?` | The app clarifies or offers a human support option. | Typed requests receive guidance, and the interface withholds an unverified FAQ answer. |
| Type the fictional message `I need someone to listen.` | College counselling and Student Success Advisor booking appear in that order. The app explains that advisor booking requires a college account. | A support phrase can redirect the conversation before FAQ matching. |
| Select **Clear chat** | The transcript and source links disappear. | The app holds the conversation in the current session. |

For Ved's explanation, trace one guided answer from the button to the support and intent gates, then to the verified FAQ and source link. Show the two root DVC targets for verification with restored artifacts. The DVC guide lists separate disposable workflows and the limits of fresh training and scoring. Describe model scores as routing signals. The component metrics come from small, mostly synthetic datasets, so use the [intent results](intent_classification.md) and the [distress report](distress_final_report.md) to explain likely errors.

The Phase 3.1 Windows verification passed all 444 tests, including the seven real-artifact cases. Both single-item integration stages executed with the corrected LF inputs and reproduced their approved report hashes. The historical intent lock entries remain byte-identical.

### Check emergency and chat controls in Chrome

Open the local app in Chrome using the approved assets. Before adding history, tab to **Emergency help** and use Enter to open and close the panel. Verify the focus outline and the official support link.

At a desktop viewport of 1440 by 1060 and a mobile viewport of 390 by 844, add at least three fictional turns so the conversation scrolls. Run the following in DevTools with the panel closed. Then open it and run the check again. It aligns **Clear chat** with the top of the chat scroll area, where the controls previously overlapped.

```javascript
{
  const clear = [...document.querySelectorAll("button")]
    .find(button => button.innerText.trim() === "Clear chat");
  const help = document.querySelector(".campus-emergency summary");
  const main = document.querySelector("#stMain");
  main.scrollTop += clear.getBoundingClientRect().top - main.getBoundingClientRect().top;
  const hit = (element, xFraction, yFraction) => {
    const rect = element.getBoundingClientRect();
    return element.contains(document.elementFromPoint(
      rect.left + xFraction * rect.width, rect.top + yFraction * rect.height
    ));
  };
  console.assert([.15, .5, .85].every(x => [.25, .5, .75].every(y => hit(clear, x, y))));
  console.assert(hit(help, .5, .5));
}
```

With the panel open, verify that its link is visible and click **Clear chat**. Check that the transcript and source links disappear and that **Emergency help** still opens. Open a separate browser session and confirm it starts with an empty history. Chrome verified all nine Clear chat hit targets in each panel state at both viewport sizes, keyboard activation with a focus outline, and pointer clearing with the panel open. The existing Streamlit tests verify that emergency help stays available during routing failures and that sessions keep separate histories.

## Prepare the approved HTML report

Ubaid assembles and executes the combined `notebooks/04_final_project.ipynb`. Ved can export the reviewed copy after the team approves its contents. Use the integration evidence above and the [system architecture](architecture.md) in the combined report.

After approval, export the already executed notebook to a local preview. Run this with the project environment active.

```bash
python -m nbconvert --to html --no-input --sanitize-html --embed-images --output index --output-dir .pytest_cache/release-preview notebooks/04_final_project.ipynb
```

Open the HTML locally and check the figures, metrics, and links. Review the visible report and its HTML source for credentials, private paths, row-level data, supplied course PDFs, student messages, identifiers, and restricted source text. `--no-input` hides code cells from the export but leaves their outputs available for inspection. Follow the [nbconvert options](https://nbconvert.readthedocs.io/en/stable/config_options.html) for the export.

After the team approves the HTML and the repository owner authorizes publication, use the agreed `docs/index.html` destination. The Pages site serves the static report. Run the Streamlit demo locally using the user manual. [GitHub Pages overview](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)
