"""Render aggregate-only charts for the distress dataset."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .distress_data_preparation import REPORT, ROOT, SPLITS

COLORS = ("#346A8C", "#AE4E35")
LABELS = ("No support signal", "Offer support")


def main() -> None:
    stats = json.loads((ROOT / REPORT).read_bytes())
    folder = ROOT / "reports/figures"
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    counts = [[stats["splits"][split]["labels"][str(label)] for split in SPLITS] for label in range(2)]
    for label, values in enumerate(counts):
        bars = ax.bar([i + (label - 0.5) * 0.33 for i in range(3)], values, width=0.33,
                      color=COLORS[label], label=LABELS[label])
        ax.bar_label(bars, padding=4)
    ax.set_xticks(range(3), ["Train", "Validation", "Held-out test"])
    ax.set_ylim(0, max(map(max, counts)) * 1.24)
    ax.set(ylabel="Fictional messages", title="Distress dataset class support by split")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "distress_class_support.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    words = stats["words"]
    lengths = range(words["min"], words["max"] + 1)
    for label, hist in words["histogram_by_label"].items():
        ax.plot(lengths, [hist.get(str(length), 0) for length in lengths], marker="o", markersize=4,
                color=COLORS[int(label)], label=LABELS[int(label)])
    ax.set(xlabel="Words per message", ylabel="Fictional messages", title="Text length by support label")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "distress_text_length.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
