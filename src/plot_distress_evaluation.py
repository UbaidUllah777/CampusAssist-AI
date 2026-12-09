"""Plot final evaluation figures from the frozen public aggregates."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .distress_data_preparation import ROOT

NAMES = ("baseline", "distilbert", "keyword_only", "combined")
LABELS = ("TF-IDF", "DistilBERT", "Phrases", "Combined")
PARTITIONS = ("original", "challenge")
TITLES = ("Original held-out", "Synthetic challenge")
COLORS = ("#346A8C", "#AE4E35", "#477B65")


def main() -> None:
    results = json.loads((ROOT / "reports/metrics/distress_final_evaluation.json").read_bytes())["partitions"]
    folder = ROOT / "reports/figures"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, PARTITIONS, TITLES):
        systems = results[name]["systems"]
        for index, (metric, label, color) in enumerate(zip(
            ("accuracy", "recall", "specificity"), ("Accuracy", "Recall", "Specificity"), COLORS
        )):
            ax.bar(np.arange(4) + (index - 1) * .23, [systems[key][metric] for key in NAMES],
                   width=.23, color=color, label=label)
        ax.set_xticks(np.arange(4), [f"{label}\nn={systems[key]['metric_messages']}" for key, label in zip(NAMES, LABELS)])
        ax.set(title=f"{title} · {systems['combined']['groups']} groups", ylim=(0, 1.05))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Final distress evaluation by dataset")
    fig.savefig(folder / "distress_final_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), layout="constrained")
    for row, name, title in zip(axes, PARTITIONS, TITLES):
        for ax, key, label in zip(row, NAMES, LABELS):
            result = results[name]["systems"][key]
            matrix = np.array(result["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=30)
            for (i, j), count in np.ndenumerate(matrix):
                ax.text(j, i, str(count), ha="center", va="center", color="white" if count > 16 else "#16304A")
            ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted",
                   title=f"{label} · n={result['metric_messages']}")
        row[0].set_ylabel(f"{title}\nTrue label")
    fig.suptitle("Confusion matrices · labels 0 and 1")
    fig.savefig(folder / "distress_final_confusions.png", dpi=150)
    plt.close(fig)

    keys = (
        ("keyword_matches", "Phrase matches"),
        ("urgent_resource_activations", "Urgent-resource flags"),
        ("recovered_positives", "Recovered positives"),
        ("additional_false_positives", "Added false positives"),
        ("unavailable_with_keyword", "Unavailable with phrase"),
        ("unavailable_fallback_without_keyword", "Fallback without phrase"),
        ("remaining_missed_positives", "Remaining misses"),
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    for i, (name, title, color) in enumerate(zip(PARTITIONS, TITLES, COLORS)):
        values = results[name]["contributions"]
        bars = ax.barh(np.arange(len(keys)) + (i - .5) * .34, [values[k] for k, _ in keys], height=.34,
                       color=color, label=f"{title} (n={results[name]['systems']['combined']['messages']})")
        ax.bar_label(bars, padding=4)
    ax.set_yticks(range(len(keys)), [label for _, label in keys])
    ax.invert_yaxis()
    ax.set_xlabel("Messages")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Phrase overrides and unavailable-score routing")
    ax.set_xlim(0, max(results[name]["contributions"][key] for name in PARTITIONS for key, _ in keys) * 1.3 + 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(folder / "distress_final_routing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
