"""Build paired benchmark tables and the main figure from recorded trials."""
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/stages10-14")
SEEDS = [17, 29, 43]
MODES = ["Frozen", "Hebbian", "Reward", "Routed"]
AGENTS = ["Single", "Team", "Message", "Scrambled", "Mute X", "Mute Y",
          "X only", "Y only", "Raw signs", "Random"]


def paired(rows, key, name):
    matches = [r for r in rows if r[key] == name]
    if sorted(r["seed"] for r in matches) != SEEDS:
        raise ValueError(f"Incomplete or duplicated {name} runs")
    return sorted(matches, key=lambda r: r["seed"])


def stats(x):
    return f"{100*np.mean(x):.1f} ± {100*np.std(x, ddof=1):.1f}"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    decoder, continual, nav = [json.loads((ROOT / f"{s}.json").read_text())
                               for s in ["decoder", "continual", "navigation"]]
    prior = json.loads(Path("results/stage9/stage9.json").read_text())
    if continual["hashes"] != nav["hashes"] or nav["hashes"] != prior["hashes"]:
        raise ValueError("Graph input mismatch")
    lines = ["# Benchmark tables", "", "Percent, mean ± sample SD over three seeds. Differences use paired percentage points.", "",
             "## Decoder intervention", "", "| Mode | Bits | Original recall | Refit recall | Change | Original XOR | Refit XOR |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    chart = []
    for mode in MODES:
        group = paired(decoder, "mode", mode)
        a, b = [np.array([r[k] for r in group]) for k in ("original", "refit")]
        chart.append([a[:, 0, 0].mean(), b[:, 0, 0].mean()])
        for i, length in enumerate([9, 17, 33]):
            cells = [stats(v) for v in (a[:, i, 0], b[:, i, 0], (b-a)[:, i, 0],
                                         a[:, i, 1], b[:, i, 1])]
            lines.append(f"| {mode} | {length} | " + " | ".join(cells) + " |")
    lines += ["", "## Sequential learning", "", "| Bits | Features | Stabilized | Initial recall | Retained | Change | XOR | Active units |",
              "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for length in (9, 17, 33):
        for width, stable in [(128, False), (512, False), (512, True)]:
            subset = [r for r in continual["runs"] if r["width"] == width and r["stable"] == stable]
            group = paired(subset, "length", length)
            a, b, c, d = [np.array([r[k] for r in group]) for k in ("initial", "retained", "xor", "rate")]
            cells = [stats(v) for v in (a, b, b-a, c, d)]
            lines.append(f"| {length} | {width} | {stable} | " + " | ".join(cells) + " |")
    lines += ["", "## Navigation", "", "| Controller | Success | Path efficiency | Mean steps |",
              "|---|---:|---:|---:|"]
    success = []
    for agent in AGENTS:
        group = paired(nav["runs"], "model", agent)
        s, e, steps = [np.array([r[k] for r in group]) for k in ("success", "efficiency", "steps")]
        success.append(s)
        lines.append(f"| {agent} | {stats(s)} | {stats(e)} | {steps.mean():.2f} |")
    (ROOT / "tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=.11, right=.94, top=.74, bottom=.17, wspace=.53)
    ink, teal = "#193852", "#08766f"
    fig.text(.025, .9, "Decoder recovery and target seeking", color=ink, size=22, weight="bold")
    fig.text(.025, .83, "FAFB v783   /   3 seeds   /   held-out evaluation", color=ink, size=13)
    ax, bx = axes
    for i, (a, b) in enumerate(np.array(chart)*100):
        ax.plot([a,b], [i,i], color="#a1b4c1", lw=3)
        ax.scatter(a, i, s=100, color=ink, zorder=3)
        ax.scatter(b, i, s=55, color=teal, zorder=4)
        ax.text(a-2, i, f"{a:.1f}", ha="right", va="center", color=ink)
        if abs(b-a) > 1:
            ax.text(b+2, i, f"{b:.1f}", va="center", color=teal)
    ax.set_yticks(range(4), MODES)
    ax.set_ylim(3.6,-.6)
    ax.set_xlim(35,112)
    ax.set_title("9-bit recall (%)", color=ink, weight="bold", size=14)
    ax.set_xlabel("Original (navy) → refitted (teal)", labelpad=10)
    for i, s in enumerate(np.array(success)*100):
        bx.barh(i, s.mean(), height=.62, color=teal if i in [1,2] else ink)
        bx.text(s.mean()+2, i, f"{s.mean():.1f}", va="center")
    bx.set_yticks(range(len(AGENTS)), AGENTS)
    bx.invert_yaxis()
    bx.set_xlim(0,115)
    bx.set_title("Target reached in 20 moves (%)", color=ink, weight="bold", size=14)
    for axis in axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=11, colors=ink)
    fig.savefig(ROOT / "results.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
