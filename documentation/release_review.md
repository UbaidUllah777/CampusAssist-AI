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

On Linux, run `CAMPUSASSIST_RELEASE_CHECKS=1 python -m pytest -q tests` in the verified environment. The release tests exercise guided and typed FAQ answers with official sources, typed abstentions and referrals, the ordered counselling and advisor links, separate sessions, and the emergency control after clearing a chat.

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

## Guided-only correction checkpoint

Manual testing found a named OSAP recommendation on an unrelated typed admissions request. Weak intent generalization and a prediction-only routing decision caused that behavior. This earlier checkpoint used neutral typed clarification and exposed 12 of 21 verified active FAQ records through four expandable categories. It checked the selected ID against the returned approved record and source. The correction kept the frozen experiments, original retriever and thresholds. The later fictional typed suggestion probe stayed offline after it identified 2/10 supported paraphrases and made one unsafe suggestion across 14 expected abstentions. FAQ V2 remains a separate offline experiment.

The corrected application checkpoint recorded 488 passing tests, including 20 real-artifact checks, with zero failures, errors or skips. All 12 guide IDs returned the reviewed answer and official source. Nine withheld IDs stayed unavailable. Chrome repeated 42 earlier typed cases and 24 additional fictional probes alongside the 12 guides, for 78 turns per viewport at 1440 × 1060 and 390 × 844. The 156 turns repeat the same probes across sizes. Pointer, native Enter and Space, session isolation, Emergency help during inference and missing-artifact behavior passed. The final desktop repeat waited for source rendering to finish. A cold concurrent test passed on a rerun with a longer timeout. Both integration DVC stages passed and historical lock entries kept their original bytes.

The guided-only correction informed the final typed release. The initial static report was published through PR #6. The in-class update is recorded. Individual walkthroughs and each formal rubric dry run require separate confirmation.

## Typed FAQ correction

The router checks urgency, distress, individual requests and intent model availability before it looks for one reviewed FAQ that covers the typed request. The answer and official source come from the same stable FAQ ID. Typed questions can cover all six academic categories. The guided controls keep their original route.

The first matcher answered 23 of 30 supported questions in a frozen functional evaluation. After a vocabulary revision based on development prompts, a fresh 60-case fictional evaluation returned 26 of 30 supported answers, four supported abstentions and zero incorrect or unsafe FAQ acceptances. All five advisor cases, five distress cases and five urgent cases routed as expected. The project authored both evaluation sets internally. These results describe the tested local prompts. The original model and retrieval experiment results remain in their respective reports.

Ubaid manually tested the actual Streamlit textbox and confirmed the requested acceptance checks. Independent review recalculated both 60-case evaluations, inspected the source changes and approved the final academic deliverables. All four contributors renewed publication clearance for the corrected release. The [executed notebook](../notebooks/04_final_project.ipynb) records both execution modes. The [static HTML report](../docs/index.html) presents the evidence, and the interactive app runs locally through Streamlit. Formal dry runs, contributor walkthroughs, final presentation and submission remain separately tracked.

## Rehearse the live demo

Use the local app, fictional examples, and the [full-system diagrams](architecture.md). Run the checks before each timed team rehearsal. Show a typed question, one guided answer, an abstention and a human support path.

| Action | What to show | What it demonstrates |
| --- | --- | --- |
| Open **Emergency help** before entering text | Emergency support appears immediately. | The browser can show the approved information without invoking the models. |
| Open **Financial aid and awards** or **Tuition payments**, then select a guide | Each verified answer has an official source link. | Intent, support, and source checks all run before the app returns a guided answer. |
| Type `how to check timetable` | The app explains where to find the timetable and shows **Read the official source**. | A typed request can match a reviewed FAQ ID without using the menu. |
| Type `Where can I download my tuition receipt?` | The app asks for clarification. | The snapshot does not contain a reviewed receipt download procedure. |
| Type the fictional message `I need someone to listen.` | College counselling and Student Success Advisor booking appear in that order. The app explains that advisor booking requires a college account. | A support phrase can redirect the conversation before FAQ matching. |
| Select **Clear chat** | The transcript and source links disappear. | The app holds the conversation in the current session. |

For Ved's explanation, trace the typed request through the support checks, intent availability, vocabulary match and reviewed FAQ. Show the guided path's intent and retrieval thresholds and the two root DVC targets for verification with restored artifacts. The DVC guide lists separate disposable workflows and the limits of fresh training and scoring. Describe model scores as routing signals. The component metrics come from small, mostly synthetic datasets, so use the [intent results](intent_classification.md) and the [distress report](distress_final_report.md) to explain likely errors.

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

Export the executed notebook to a local preview with the project environment active.

```bash
python -m nbconvert --to html --no-input --sanitize-html --embed-images --output nbconvert-original --output-dir .pytest_cache/corrected-release-preview notebooks/04_final_project.ipynb
```

Use the sanitized nbconvert output as the input to the static report build. The team-local reviewed workflow preserves the notebook outputs, embeds the figures with alternative text, makes the section navigation explicit, and checks the resulting candidate in Chrome. Open the final HTML locally and check its figures, metrics and links. Review the visible report and its HTML source for credentials, private paths, row-level data, supplied course PDFs, student messages, identifiers, and restricted source text. `--no-input` hides code cells from the export but leaves their outputs available for inspection. Follow the [nbconvert options](https://nbconvert.readthedocs.io/en/stable/config_options.html) for the export.

After the team approves the HTML and the repository owner authorizes publication, use the agreed `docs/index.html` destination. The Pages site serves the static report. Run the Streamlit demo locally using the user manual. [GitHub Pages overview](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)
