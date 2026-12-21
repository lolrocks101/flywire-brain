"""Render Stage 8 held-out results and paired effects."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.stage8 import HEADS, LENGTHS, MODES, SEEDS

VARIANTS = [(m, h) for m in MODES for h in HEADS] + [("LSTM", "LSTM")]
LABELS = [f"{m} · {h.lower()}" for m, h in VARIANTS[:-1]] + ["LSTM"]
TASKS = ("recall", "xor")


def scores(rows):
    lookup = {(r["mode"], r["head"], r["length"], r["seed"]): r for r in rows}
    expected = [(m, h, length, seed) for m, h in VARIANTS
                for length in LENGTHS for seed in SEEDS]
    if len(rows) != len(expected) or set(lookup) != set(expected):
        raise ValueError("Missing or duplicate paired results")
    values = np.array([[lookup[key][task] for task in TASKS] for key in expected])
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Accuracy must be in [0, 1]")
    return 100 * values.reshape(len(VARIANTS), len(LENGTHS), len(SEEDS), 2)


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("accuracy", ["#fff0df", "#edf4f7", "#007875", "#14385c"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.8))
    fig.subplots_adjust(left=.25, right=.97, top=.72, bottom=.13, wspace=.1)
    ink = "#132e48"
    fig.text(.035, .921, "Stage 8   /   How much survives a longer sequence?",
             color=ink, weight="bold", size=21)
    fig.text(.035, .854, "Held-out accuracy   •   128 unseen sequences per seed   •   3 seeds   •   50% chance",
             color=ink, size=13)
    for j, (ax, title) in enumerate(zip(axes, ["First-bit recall", "First XOR last bit"])):
        mean = data[:, :, :, j].mean(2)
        ax.imshow(mean, cmap=cmap, vmin=40, vmax=100, aspect="auto")
        ax.set_title(title, color=ink, weight="bold", pad=12, size=15)
        ax.set_xticks(range(len(LENGTHS)), [f"{n} bits" for n in LENGTHS])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(LABELS)), LABELS if j == 0 else [])
        ax.tick_params(length=0, pad=8, colors=ink, labelsize=12)
        for y in range(2, 9, 2):
            ax.axhline(y - .5, color="white", lw=3)
        for (row, col), value in np.ndenumerate(mean):
            ax.text(col, row, f"{value:.1f}%", ha="center", va="center",
                    color="white" if value >= 75 else ink, weight="bold", size=13)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.035, .045, "Single uses one FlyWire brain. Disconnected, fixed and adaptive use four. LSTM is trained end to end.",
             size=12, color=ink)
    fig.savefig(path / "memory.png", dpi=190)
    plt.close(fig)


def report(data):
    lines = ["# Stage 8 results", "", "![Recall and XOR accuracy at three lengths](memory.png)",
             "", "Each cell shows the mean ± sample standard deviation over three seeds.",
             "Accuracy is in percent. Paired effects are in percentage points, computed within each seed.", ""]
    effects = [(f"{m} nonlinear − linear", i*2+1, i*2) for i, m in enumerate(MODES)]
    effects += [(f"{a} − {b}, {h.lower()}", VARIANTS.index((a, h)), VARIANTS.index((b, h)))
                for a, b in [("Fixed", "Disconnected"), ("Adaptive", "Fixed")] for h in HEADS]
    for j, name in enumerate(["First-bit recall", "Endpoint XOR"]):
        for title, entries in [
            ("accuracy", list(zip(LABELS, data))),
            ("paired effects", [(label, data[a]-data[b]) for label, a, b in effects])
        ]:
            lines += [f"## {name} · {title}", "", "| Comparison | 9 bits | 17 bits | 33 bits |",
                      "|---|---:|---:|---:|"]
            for label, values in entries:
                cells = [f"{r.mean():.1f} ± {r.std(ddof=1):.1f}" for r in values[:, :, j]]
                lines.append("| " + " | ".join([label] + cells) + " |")
            lines.append("")
    lines.append("[Protocol](../../STAGE8.md) · [Per-seed metrics](stage8.json)")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = scores(json.loads(args.results.read_text(encoding="utf-8"))["runs"])
    path = args.results.parent
    readme = path / "README.md"
    if readme.exists() and not readme.read_text(encoding="utf-8").startswith("# Stage 8 results\n"):
        parser.error("Choose a dedicated output folder")
    plot(data, path)
    readme.write_text(report(data), encoding="utf-8")


if __name__ == "__main__":
    main()
