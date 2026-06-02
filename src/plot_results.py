"""
plot_results.py — Visualize the ablation results.

Reads results/ablation_results.csv and produces grouped bar charts for each
experiment, saved to results/plots/.

"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT  = Path(__file__).parent.parent
CSV   = ROOT / "results" / "ablation_results.csv"
PLOTS = ROOT / "results" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

METRICS = ["precision_at_k", "recall_at_k", "mrr", "hit_at_k"]
COLORS  = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626"]

TITLES = {
    "retrieval_mode": "Experiment A — Retrieval Mode (k=5, chunk=512)",
    "chunk_size":     "Experiment B — Chunk Size (hybrid, k=5)",
    "top_k":          "Experiment C — Top-k (hybrid, chunk=512)",
}


def plot_experiment(df, exp):
    sub = df[df["experiment"] == exp]
    variants = sub["variant"].tolist()
    x = range(len(variants))
    width = 0.2

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (metric, color) in enumerate(zip(METRICS, COLORS)):
        offsets = [xi + (i - 1.5) * width for xi in x]
        ax.bar(offsets, sub[metric], width, label=metric, color=color)

    ax.set_xticks(list(x))
    ax.set_xticklabels(variants)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(TITLES.get(exp, exp), fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # value labels
    for i, metric in enumerate(METRICS):
        for xi, val in zip(x, sub[metric]):
            ax.text(xi + (i - 1.5) * width, val + 0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=7)

    out = PLOTS / f"{exp}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out.name}")


def plot_combined(df):
    """One summary figure with all three experiments side by side."""
    exps = ["retrieval_mode", "chunk_size", "top_k"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, exp in zip(axes, exps):
        sub = df[df["experiment"] == exp]
        variants = sub["variant"].tolist()
        x = range(len(variants))
        width = 0.2
        for i, (metric, color) in enumerate(zip(METRICS, COLORS)):
            offsets = [xi + (i - 1.5) * width for xi in x]
            ax.bar(offsets, sub[metric], width, label=metric, color=color)
        ax.set_xticks(list(x)); ax.set_xticklabels(variants)
        ax.set_ylim(0, 1.05); ax.set_title(TITLES[exp], fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        if exp == "top_k":
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("RagEval — Retrieval Ablation Study", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS / "ablation_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.name}")


def main():
    df = pd.read_csv(CSV)
    for exp in ["retrieval_mode", "chunk_size", "top_k"]:
        plot_experiment(df, exp)
    plot_combined(df)
    print("\nAll plots saved to results/plots/")


if __name__ == "__main__":
    main()
