"""Render the FAQ evaluation figures from the saved aggregate reports."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .data_preparation import LABELS, ROOT
from .evaluate_faq import OUTCOMES, TEST, VALIDATION, read_json


INTENT_NAMES = {
    "financial_aid_awards": "Financial aid & awards", "tuition_payments": "Tuition payments",
    "refunds_withdrawals": "Refunds & withdrawals", "course_registration": "Course registration",
    "timetable_access": "Timetable access", "student_portal_access": "Student Portal access",
}
OUTCOME_NAMES = ("Correct FAQ", "Wrong FAQ", "Correct abstention", "Over-abstention", "Unsafe acceptance")
COLORS = ("#137C80", "#C15C30", "#3575B5", "#919DAC", "#A63D43")


def save(figure, output: Path) -> None:
    figure.savefig(output, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def label_counts(axis, bars) -> None:
    axis.bar_label(bars, labels=[str(int(bar.get_width())) for bar in bars], padding=4, fontsize=9)


def plot(root: Path = ROOT) -> None:
    """Plot the exact values stored by the frozen evaluation."""
    validation, heldout = read_json(root / VALIDATION), read_json(root / TEST)
    output = root / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    names = [INTENT_NAMES[key] for key in LABELS]
    positions = list(range(len(names)))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True, layout="constrained")
    for axis, report, split in zip(axes, (validation, heldout), ("Validation", "Held-out test"), strict=True):
        data = report["support"]["by_intent"]
        supported = [data[intent]["match"] for intent in LABELS]
        abstain = [data[intent]["abstain"] for intent in LABELS]
        axis.barh(positions, supported, color=COLORS[0], label="Supported")
        axis.barh(positions, abstain, left=supported, color=COLORS[2], label="Expected abstention")
        for index, count in enumerate(supported):
            axis.text(count + abstain[index] + 0.3, index, str(count + abstain[index]), va="center", fontsize=9)
        axis.set(title=f"{split} (n={report['support']['queries']})", xlabel="Fictional queries", yticks=positions,
                 yticklabels=names, xlim=(0, max(sum(x.values()) for x in data.values()) + 5))
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8)
    figure.suptitle("FAQ evaluation corpus by supplied intent")
    save(figure, output / "faq_evaluation_support.png")

    grid = validation["grid"]
    similarities = sorted({row["settings"]["min_similarity"] for row in grid})
    margins = sorted({row["settings"]["min_margin"] for row in grid})
    index = {(row["settings"]["min_similarity"], row["settings"]["min_margin"]): row for row in grid}
    chosen = validation["selected"]["settings"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    panels = (
        ("Correct supported retrieval (C/S)", "correct_supported_retrieval", "Blues"),
        ("Unsafe acceptance (F/U)", "unsafe_acceptance_rate", "Oranges"),
    )
    for axis, (title, key, cmap) in zip(axes, panels, strict=True):
        metrics = [[index[similarity, margin]["metrics"][key] for margin in margins] for similarity in similarities]
        matrix = [[cell["value"] for cell in row] for row in metrics]
        maximum = max(max(row) for row in matrix)
        axis.imshow(matrix, vmin=0, vmax=maximum or 1, cmap=cmap, aspect="auto")
        for y, row in enumerate(metrics):
            for x, cell in enumerate(row):
                foreground = "white" if maximum and cell["value"] > 0.72 * maximum else "#172337"
                axis.text(x, y, f"{cell['numerator']}/{cell['denominator']}", ha="center", va="center",
                          fontsize=9, color=foreground)
        x, y = margins.index(chosen["min_margin"]), similarities.index(chosen["min_similarity"])
        axis.add_patch(plt.Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fill=False, color="#20283A", linewidth=2))
        axis.set(title=title, xlabel="Minimum cosine margin", ylabel="Minimum cosine similarity",
                 xticks=list(range(len(margins))), xticklabels=[f"{n:.2f}" for n in margins],
                 yticks=list(range(len(similarities))), yticklabels=[f"{n:.2f}" for n in similarities])
    figure.suptitle("Validation operating points · outlined cell is the frozen choice")
    save(figure, output / "faq_validation_thresholds.png")

    figure, axis = plt.subplots(figsize=(8, 4.0), layout="constrained")
    counts = [heldout["outcomes"][key] for key in OUTCOMES]
    bars = axis.barh(OUTCOME_NAMES, counts, color=COLORS)
    label_counts(axis, bars)
    axis.invert_yaxis()
    axis.set(title=f"Held-out retrieval decisions (n={heldout['counts']['N']})", xlabel="Fictional queries",
             xlim=(0, max(counts) + 6))
    save(figure, output / "faq_heldout_outcomes.png")

    figure, axis = plt.subplots(figsize=(9, 4.7), layout="constrained")
    per_intent = heldout["by_intent"]
    previous = [0] * len(names)
    for key, label, color in zip(OUTCOMES, OUTCOME_NAMES, COLORS, strict=True):
        values = [per_intent[intent]["outcomes"][key] for intent in LABELS]
        axis.barh(positions, values, left=previous, label=label, color=color)
        for y, (left, width) in enumerate(zip(previous, values, strict=True)):
            if width:
                axis.text(left + width / 2, y, str(width), va="center", ha="center",
                          color="white" if key != "over_abstention" else "#172337", fontsize=8)
        previous = [left + width for left, width in zip(previous, values, strict=True)]
    axis.invert_yaxis()
    axis.set(title="Held-out outcomes by supplied intent", xlabel="Fictional queries", yticks=positions, yticklabels=names)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, frameon=False)
    save(figure, output / "faq_heldout_by_intent.png")


if __name__ == "__main__":
    plot()
