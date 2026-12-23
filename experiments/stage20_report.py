"""Rebuild learning curves, held-out comparisons and damage report."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from experiments.stage18 import OUT, SEEDS

ORDER = ("FlyWire", "GRU", "Local", "Rewired", "One-hot", "SNN", "PPO", "DQN")
COLORS = ("#00786d", "#283d78", "#bd530a", "#9167ad", "#9a7b13", "#508abe", "#c75076", "#697480")


def interval(values):
    return t.ppf(.975, len(values)-1)*np.std(values, ddof=1)/np.sqrt(len(values))


def main():
    rows = sum([json.loads((OUT/f"{key}.json").read_text()) for key in ("metrics", "controls")], [])
    recovery = json.loads((OUT/"recovery.json").read_text())
    pairs = {(r["model"], r["seed"]): r for r in rows}
    if len(pairs) != len(rows) or len(rows) != len(SEEDS)*len(ORDER):
        raise ValueError("Incomplete comparison")
    steps = np.array([c["episodes"] for c in rows[0]["curve"]])
    def matrix(model, get):
        return 100*np.array([get(pairs[model, seed]) for seed in SEEDS])
    curves = {m: matrix(m, lambda r: [c["success"] for c in r["curve"]]) for m in ORDER}
    def auc(m):
        y = curves[m]
        return ((y[:, 1:]+y[:, :-1])*.5*np.diff(steps)).sum(1)/steps[-1]

    lines = ["# Held-out foraging results", "",
             "Percentages across five seeds. Intervals are Student t half-widths (95%). "
             "AUC is the time-averaged collection rate over the learning curve.",
             "", "| Policy | Collected | No collision | Both | Dense | AUC | FlyWire minus policy (points) | Paired AUC gap |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    def stat(x):
        return f"{x.mean():.1f} ± {interval(x):.1f}"
    for i, (m, color) in enumerate(zip(ORDER, COLORS)):
        values = curves[m]
        final = values[:, -1]
        dense = matrix(m, lambda r: r["dense"]["success"])
        safe = matrix(m, lambda r: r["curve"][-1]["safe"])
        both = matrix(m, lambda r: r["curve"][-1]["safe_success"])
        gap = curves["FlyWire"][:, -1]-final
        cells = [m, stat(final), f"{safe.mean():.1f}", f"{both.mean():.1f}",
                 stat(dense), stat(auc(m)), stat(gap), stat(auc("FlyWire")-auc(m))]
        lines.append("| " + " | ".join(cells) + " |")
        left.plot(steps, values.mean(0), "o-", ms=4, lw=3 if i == 0 else 1.6, label=m, color=color)
        right.scatter(final, np.full(len(final), i), color=color, s=35, alpha=.55)
        right.plot(final.mean(), i, "D", color=color, mec="white", ms=10)
        right.text(102, i, f"{final.mean():.1f}", va="center", color=color, weight="bold")
    left.set_title("Learning on fresh layouts", loc="left", weight="bold")
    left.set_xlabel("Training episodes")
    left.set_ylabel("Held-out food collection (%)")
    left.set_xticks(steps)
    left.legend(ncol=2, frameon=False, loc="lower right")
    right.set_title("Final collection rate   /   ◆ mean, ● seeds", loc="left", weight="bold")
    right.set_yticks(range(len(ORDER)), ORDER)
    right.set_xlim(45, 110)
    right.invert_yaxis()
    right.set_xlabel("Held-out food collection (%)")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(OUT/"learning.png", dpi=160)
    plt.close(fig)

    lines += ["", "## Fixed lesion and additional training", "",
              "| Seed | Clean | Damaged | +640 | +1,280 | +2,560 |",
              "|---|---:|---:|---:|---:|---:|"]
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    series = []
    for seed, clean in zip(SEEDS, curves["FlyWire"][:, -1]):
        y = [clean]+[r["success"]*100 for r in recovery if r["seed"] == seed]
        if len(y) != 5 or y[1] != 100*pairs["FlyWire", seed]["damage"]["success"]:
            raise ValueError("Checkpoint replay mismatch")
        series.append(y)
        ax.plot(y, "o-", alpha=.35, color="#68829c", ms=4)
        lines.append(f"| {seed} | " + " | ".join(f"{v:.1f}" for v in y) + " |")
    mean = np.mean(series, axis=0)
    lines.append("| Mean | " + " | ".join(f"{v:.1f}" for v in mean) + " |")
    ax.plot(mean, "o-", lw=3, color=COLORS[0])
    for i, v in enumerate(mean):
        ax.text(i, v+5, f"{v:.1f}%", ha="center", color=COLORS[0], weight="bold")
    ax.set_xticks(range(5), ["Clean", "Damaged", "+640", "+1,280", "+2,560"])
    ax.set_xlabel("Additional training episodes with the same 10% lesion")
    ax.set_ylabel("Food collection (%)")
    ax.set_ylim(-4, 117)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Recovery after damage   /   mean and five individual seeds", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"recovery.png", dpi=160)
    plt.close(fig)
    (OUT/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
