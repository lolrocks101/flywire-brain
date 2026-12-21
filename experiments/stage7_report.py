"""Summarize complete Stage 7 runs, without access to the raw connectome."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.stage7 import MODELS, SEEDS, TASKS

CONDITIONS = ["clean", "few", "noisy", "damage"]


def summarize(report):
    runs = {(r["model"], r["seed"]): r for r in report["runs"]}
    keys = {(m, s) for m in MODELS for s in SEEDS}
    if set(runs) != keys or len(runs) != len(report["runs"]) or report["tasks"] != TASKS:
        raise ValueError("Expected one run per model and seed with matched tasks")

    def values(key):
        return np.array([[runs[m, s][key] for s in SEEDS] for m in MODELS])

    scores = np.stack([values(key) for key in CONDITIONS], axis=2) * 100
    if scores.shape != (len(MODELS), len(SEEDS), 4, 3) or not np.all((scores >= 0) & (scores <= 100)):
        raise ValueError("Invalid accuracy data")
    costs = [values(key) for key in ("ms_per_sample", "mj_per_sample", "peak_mib")]
    if not np.all(np.isfinite(costs)) or np.min(costs) <= 0:
        raise ValueError("Invalid resource data")
    return scores, costs, values("trainable")[:, 0]


def plot(scores, costs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.55, 1, 1]})
    fig.subplots_adjust(left=.105, right=.965, top=.73, bottom=.20, wspace=.22)
    ink = "#172c42"
    fig.text(.025, .91, "Stage 7   /   Temporal classification on the RTX 5060 Laptop GPU",
             fontsize=18, weight="bold", color=ink)
    fig.text(.025, .84, "64 training sequences   •   64 unseen sequences   •   3 seeds   •   same inputs for all models",
             fontsize=11, color=ink)
    ax = axes[0]
    clean = scores[:, :, 0].mean(1)
    ax.imshow(clean, aspect="auto", cmap="Blues", vmin=35, vmax=100)
    ax.set_xticks(range(3), ["Recall", "XOR", "Majority"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(7), MODELS)
    ax.tick_params(length=0, pad=7, colors=ink)
    for (i, j), v in np.ndenumerate(clean):
        ax.text(j, i, f"{v:.1f}%", ha="center", va="center",
                color="white" if v > 72 else ink, weight="bold")
    for ax, metric, title in zip(axes[1:], costs, ["Inference  /  ms", "GPU energy  /  mJ"]):
        ax.set_xscale("log")
        ax.set_ylim(6.5, -.5)
        ax.set_yticks([])
        ax.grid(axis="x", which="major", color="#dbe2e8")
        ax.set_title(title, color=ink, size=11, pad=9)
        ax.set_xlim(metric.min() / 2, metric.max() * 22)
        for i, row in enumerate(metric):
            ax.plot([min(row), max(row)], [i, i], color=ink, lw=1.5)
            ax.scatter(row.mean(), i, color="#087f78", zorder=3)
            ax.text(row.max()*1.35, i, f"{row.mean():.3g}", va="center", color=ink, size=9)
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.025, .082, "Accuracy is the mean across seeds. Each task has a 50% chance baseline. Costs are per sequence at batch size 64 on log scales.",
             fontsize=10, color=ink)
    fig.text(.025, .04, "Dots show means and lines span seed ranges. Energy integrates whole-GPU power during inference. FlyWire-100 processes sequences serially.",
             fontsize=10, color=ink)
    fig.savefig(path / "stage7.png", dpi=220)
    svg = path / "stage7.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    path = args.results.parent
    readme = path / "README.md"
    if readme.exists() and not readme.read_text(encoding="utf-8").startswith("# Stage 7 results\n"):
        parser.error("Use a dedicated results directory to avoid replacing another README")
    report = json.loads(args.results.read_text(encoding="utf-8"))
    scores, costs, counts = summarize(report)
    plot(scores, costs, path)
    macro = scores.mean(-1)

    def stats(row):
        return f"{row.mean():.1f} ± {row.std(ddof=1):.1f}"

    lines = ["# Stage 7 results", "", f"Tested on {report['gpu']} with PyTorch {report['torch']}.",
             "", "![Accuracy, time and estimated energy](stage7.png)", "",
             "## Held-out accuracy", "",
             "Values are percentages, mean ± sample SD across three seeds. The first three columns use 64 clean training examples. The remaining columns average the three tasks within each seed. Chance is 50%.",
             "", "| Model | Recall | XOR | Majority | Clean | 8 examples | Input noise | Feature loss |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, model in enumerate(MODELS):
        values = np.column_stack([scores[i, :, 0], macro[i]])
        lines.append("| " + " | ".join([model] + [stats(col) for col in values.T]) + " |")
    lines += ["", "## Paired differences", "",
              "Clean macro accuracy minus single FlyWire on the same seed, in percentage points. Positive values favor the listed model. These are descriptive comparisons with overlapping test sets across seeds.",
              "", "| Model | Seed 17 | Seed 29 | Seed 43 | Mean ± SD |", "|---|---:|---:|---:|---:|"]
    for i, model in enumerate(MODELS[1:], 1):
        diff = macro[i, :, 0] - macro[0, :, 0]
        lines.append("| " + " | ".join([model] + [f"{d:+.1f}" for d in diff] + [stats(diff)]) + " |")
    lines += ["", "## Inference cost", "",
              "Means across seeds for a batch of 64, divided by 64 for time and energy. Peak memory is PyTorch allocation during inference, including resident tensors. Energy estimates include background GPU draw.",
              "", "| Model | Trainable parameters | ms / sequence | mJ / sequence | Peak MiB |", "|---|---:|---:|---:|---:|"]
    for i, model in enumerate(MODELS):
        lines.append("| " + " | ".join([model, f"{counts[i]:,}"] +
                                       [f"{c[i].mean():.4g}" for c in costs]) + " |")
    lines += ["", "[Protocol and limitations](../../STAGE7.md) · [Raw metrics](stage7.json) · [Vector figure](stage7.svg)", ""]
    readme.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
