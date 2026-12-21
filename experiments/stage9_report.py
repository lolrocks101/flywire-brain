"""Summarize complete Stage 9 checkpoint evaluations."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.stage9 import LENGTHS, MODES, SEEDS


def summarize(report):
    rows = report["runs"]
    lookup = {(row["mode"], row["seed"]): row for row in rows}
    keys = [(mode, seed) for mode in MODES for seed in SEEDS]
    if (len(rows) != len(keys) or set(lookup) != set(keys)
            or tuple(report["lengths"]) != LENGTHS or report["tasks"] != ["recall", "xor"]):
        raise ValueError("Missing, duplicate or mismatched runs")
    scores = np.array([lookup[key]["accuracy"] for key in keys])
    if scores.shape != (len(keys), 3, 2) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid accuracy")
    return scores.reshape(len(MODES), len(SEEDS), 3, 2) * 100


def plot(scores, folder, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.subplots_adjust(left=.08, right=.97, top=.69, bottom=.22, wspace=.17)
    ink = "#162e48"
    fig.text(.04, .90, "Stage 9   /   What survives after learning?", size=21, weight="bold", color=ink)
    fig.text(.04, .825, "Accuracy after checkpoint reload   •   128 held-out sequences per seed   •   3 seeds",
             size=13, color=ink)
    for j, ax in enumerate(axes):
        ax.set_title(["First-bit recall", "First XOR last bit"][j], color=ink, weight="bold", size=14)
        ax.set_ylim(30, 104)
        ax.set_yticks(range(30, 101, 10), [f"{v}%" for v in range(30, 101, 10)])
        ax.set_xticks(range(3), [f"{n} bits" for n in LENGTHS])
        ax.set_xlim(-.5, 2.5)
        ax.grid(axis="y", color="#e3e8eb")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=ink, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.axhline(50, color=ink, ls="--", lw=1)
        for i, (mode, color, marker) in enumerate(zip(
                MODES, ["#52647a", "#ba5416", "#196bc4", "#007961"], "osD^")):
            data = scores[i, :, :, j]
            x = np.arange(3) + (i - 1.5) * .18
            ax.vlines(x, data.min(0), data.max(0), color=color, lw=1.5)
            ax.scatter(x, data.mean(0), marker=marker, color=color, s=65, label=mode, zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,.065), frameon=False, ncol=4, fontsize=12)
    fig.text(.5,.035,"Markers show means, lines span seed ranges and the dashed line marks chance.",
             ha="center", color=ink, size=11)
    fig.savefig(folder / "learning.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    fig.subplots_adjust(left=.08, right=.97, top=.68, bottom=.17, wspace=.25)
    fig.text(.04, .89, "Learned routing shares", size=20, weight="bold", color=ink)
    fig.text(.04, .79, "Rows send to columns. Each source started with equal shares of 33.3%.",
             color=ink, size=13)
    for ax, seed in zip(axes, SEEDS):
        row = next(r for r in report["runs"] if r["mode"] == "Routed" and r["seed"] == seed)
        routes = np.array(row["routes"])
        ax.imshow(routes, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"Seed {seed}", color=ink, weight="bold")
        ax.set_xticks(range(4), [f"B{i}" for i in range(4)])
        ax.set_yticks(range(4), [f"B{i}" for i in range(4)])
        ax.tick_params(length=0, pad=6, colors=ink, labelsize=12)
        for (i, j), value in np.ndenumerate(routes):
            ax.text(j, i, "—" if i == j else f"{value:.0%}", ha="center", va="center",
                    color="white" if value > .59 else ink, size=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(folder / "routes.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    path = parser.parse_args().results
    report = json.loads(path.read_text(encoding="utf-8"))
    data = summarize(report)
    readme = path.parent / "README.md"
    if readme.exists() and not readme.read_text(encoding="utf-8").startswith("# Stage 9 results"):
        parser.error("Use a dedicated output directory")
    plot(data, path.parent, report)
    lines = ["# Stage 9 results", "", "![Held-out accuracy by length](learning.png)", "",
             "Means ± sample SD across three seeds. The last two rows in each table show paired differences in percentage points.", ""]
    for j, task in enumerate(["First-bit recall", "Endpoint XOR"]):
        lines.extend([f"## {task}", "", "| Accuracy (%) | 9 bits | 17 bits | 33 bits |",
                      "|---|---:|---:|---:|"])
        entries = list(zip(MODES, data)) + [("Reward − Frozen", data[2]-data[0]),
                                            ("Routed − Reward", data[3]-data[2])]
        for name, values in entries:
            cells = [f"{a.mean():.1f} ± {a.std(ddof=1):.1f}" for a in values[:, :, j].T]
            lines.append("| " + " | ".join([name] + cells) + " |")
        lines.append("")
    lines += ["## Learned routing shares", "",
              "![Routing shares by seed](routes.png)", "",
              "Each source splits its outgoing routing budget across three destinations. Initial shares were 33.33% each. Synaptic gains apply separately.", "",
              "| Seed | Source | Brain 0 | Brain 1 | Brain 2 | Brain 3 |", "|---|---|---:|---:|---:|---:|"]
    for row in report["runs"]:
        if row["mode"] == "Routed":
            for i, routes in enumerate(row["routes"]):
                cells = ["—" if i == j else f"{100*p:.2f}%" for j, p in enumerate(routes)]
                lines.append(f"| {row['seed']} | Brain {i} | " + " | ".join(cells) + " |")
    lines += ["", "[Protocol](../../STAGE9.md) · [Per-seed metrics](stage9.json)", ""]
    readme.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
