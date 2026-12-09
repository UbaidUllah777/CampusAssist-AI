"""Render the Phase 2 aggregate learning curves and threshold comparison."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .distress_data_preparation import ROOT


def main() -> None:
    report = json.loads((ROOT / "reports/metrics/distress_training.json").read_bytes())
    folder = ROOT / "reports/figures"
    history = report["distilbert"]["history"]
    epochs = [item["epoch"] for item in history]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(epochs, [item["train_loss"] for item in history], color="#346A8C", label="Training")
    ax.plot(epochs, [item["validation_loss"] for item in history], color="#AE4E35", label="Validation")
    best = report["distilbert"]["best_epoch"]
    ax.axvline(best, color="#555555", linestyle=":", label=f"Restored epoch {best}")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Frozen DistilBERT head learning curves")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(folder / "distress_head_training_history.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    for ax, name, title in zip(axes, ("baseline", "distilbert"), ("TF-IDF logistic regression", "Frozen DistilBERT")):
        rows = [row for row in report["threshold_grid"] if row["model"] == name]
        cutoffs = [row["threshold"] for row in rows]
        ax.plot(cutoffs, [row["validation"]["recall"] for row in rows], color="#346A8C", label="Recall")
        ax.plot(cutoffs, [row["validation"]["specificity"] for row in rows], color="#AE4E35", label="Specificity")
        ax.axhline(0.85, color="#346A8C", linestyle=":", alpha=0.65, label="Recall target")
        ax.axhline(0.70, color="#AE4E35", linestyle=":", alpha=0.65, label="Specificity target")
        point = report["models"][name]["operating_point"]
        if point["threshold"] is not None:
            ax.axvline(point["threshold"], color="#555555", linestyle="--", label="Model operating point")
        ax.set(xlabel="Positive-class threshold", title=title, ylim=(-0.02, 1.04))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Validation rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Validation recall and specificity tradeoffs")
    fig.savefig(folder / "distress_threshold_tradeoffs.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
