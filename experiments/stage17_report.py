"""Regenerate tables and plots from the Stage 17 GPU output."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stage17 import OUT, SEEDS

METHODS = ("Original", "Timing", "Routing", "Scaling", "Combined", "Dropout",
           "Lesion", "Refit", "Recalibrated", "Cut", "Relay cut")
DESTS = ("Motor", "Descending")


def main():
    rows = json.loads((OUT/"metrics.json").read_text())["runs"]
    records = {(r["dest"], r["method"], r["seed"]): r for r in rows}
    if len(records) != len(rows) or len(rows) != len(METHODS)*len(DESTS)*len(SEEDS):
        raise ValueError("Incomplete or duplicate runs")

    def values(dest, method, key):
        return np.array([records[dest, method, s].get(key, np.nan) for s in SEEDS])

    lines = ["# Stage 17 results", "",
             "Five-seed means. Cue, lane, noise and shift are percentages. "
             "Steps include timeouts. Variable counts refer to held-out responses."]
    for dest in DESTS:
        lines += ["", f"## {dest}", "",
                  "| Condition | Variable | Cue | Lane | Steps | Noise | Shift | Cue by seed (101, 113, 127, 139, 151) |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for method in METHODS:
            cells = [method]
            for key in ("variable", "cue", "success", "mean_steps", "noise", "shift"):
                v = values(dest, method, key).mean()
                if key not in ("variable", "mean_steps"):
                    v *= 100
                cells.append("—" if np.isnan(v) else f"{v:.1f}")
            cells.append(", ".join(f"{v*100:.1f}" for v in values(dest, method, "cue")))
            lines.append("| " + " | ".join(cells) + " |")
    (OUT/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, subset, title in zip(axes, (METHODS[:5], METHODS[5:]),
                                 ("Recovering the visual signal", "Stress tests and recovery")):
        y = np.arange(len(subset))
        for offset, key, color, label in [(-.18, "cue", "#006b72", "Cue accuracy"),
                                          (.18, "success", "#4655a4", "Lane success")]:
            samples = np.stack([values("Motor", m, key) for m in subset])*100
            means = samples.mean(1)
            ax.barh(y+offset, means, height=.33, color=color, label=label)
            for i, v in enumerate(means):
                ax.text(v+1.4, i+offset, f"{v:.1f}", va="center", fontsize=9)
        ax.set_yticks(y, subset)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Five-seed mean (%)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, -.32), ncol=2, frameon=False)
    fig.savefig(OUT/"motor.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
