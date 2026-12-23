"""Rebuild paired tables and figures from the saved benchmark."""
import json
from itertools import product

import numpy as np
from scipy.stats import t

from experiments.stage15 import BASELINES, GRAPHS, OUT, SEEDS, TASKS

PORTS = list(product((1, 3), ("Random", "Visual"), ("Random", "Descending", "Motor")))
DEFAULT = PORTS[0]


def interval(x):
    x = np.asarray(x)
    return t.ppf(.975, len(x)-1)*x.std(axis=0, ddof=1)/np.sqrt(len(x))


def load():
    raw = json.loads((OUT/"metrics.json").read_text())["runs"]
    lane = json.loads((OUT/"steering.json").read_text())
    runs = {(r["model"], r.get("gain"), r.get("source"), r.get("dest"), r["seed"]): r
            for r in raw}
    moves = {(r["gain"], r["source"], r["dest"], r["seed"]): r for r in lane}
    keys = [(m, *p) for m in GRAPHS for p in PORTS] + [(m, None, None, None) for m in BASELINES]
    controls = [(0, k, k) for k in ("Random", "Oracle")]
    if (len(raw) != len(runs) or len(lane) != len(moves)
            or set(runs) != {(*k, s) for k in keys for s in SEEDS}
            or set(moves) != {(*k, s) for k in PORTS + controls for s in SEEDS}):
        raise ValueError("Missing or duplicated conditions")
    for p in PORTS:
        for s in SEEDS:
            if moves[(*p, s)]["cue_accuracy"] != runs[("FAFB", *p, s)]["clean"][3]:
                raise ValueError("Cue scores differ")
    return runs, moves, keys, controls


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, moves, keys, controls = load()
    def scores(key, field="clean"):
        return 100*np.array([runs[(*key, s)][field] for s in SEEDS])

    def stat(x):
        return f"{x.mean():.1f} ± {interval(x):.1f}"

    def header(cols):
        return ["", "| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)]

    def label(k):
        return " · ".join(str(a) for a in k if a is not None)

    lines = ["# Stages 15 and 16", "",
             "Accuracy in percent, mean ± 95% t half-width across five seeds. "
             "Macro averages weight all four tasks equally. Conditions list model, gain, input and output."]
    lines += header(["Condition", *TASKS, "Macro", "8 examples", "Noise", "Shift", "Lesion"])
    for k in keys:
        clean = scores(k)
        cells = [stat(v) for v in clean.T] + [stat(scores(k, f).mean(1))
                 for f in ("clean", "few", "noise", "shift")]
        cells.append(stat(scores(k, "lesion").mean(1)) if k[0] in GRAPHS else "—")
        lines.append("| " + " | ".join([label(k), *cells]) + " |")

    lines += ["", "## Paired differences in percentage points", ""]
    lines += header(["Difference", *TASKS, "Macro"])
    for a, b in [(("FAFB", *DEFAULT), k) for k in keys if k[0] != "FAFB"
                 and (k[1:] == DEFAULT or k[0] in BASELINES)] + [
                     (("FAFB", *p), ("FAFB", *DEFAULT)) for p in PORTS[1:6]]:
        d = scores(a)-scores(b)
        lines.append("| " + " | ".join([label(a)+" minus "+label(b),
                     *map(stat, d.T), stat(d.mean(1))]) + " |")

    lines += ["", "## Lane steering", ""]
    lines += header(["Gain · input · output", "Variable outputs (mean)", "Cue (%)",
                     "Reached goal (%)", "Steps including timeouts"])
    for p in PORTS + controls:
        rows = [moves[(*p, s)] for s in SEEDS]
        active = np.mean([runs[("FAFB", *p, s)]["active"] for s in SEEDS]) if p[0] else None
        cells = [label(p) if p[0] else p[1]+" policy",
                 f"{active:.1f}" if p[0] else "—",
                 stat(scores(("FAFB", *p))[:, 3]) if p[0] else "—",
                 stat(np.array([100*r["success"] for r in rows])),
                 stat(np.array([r["mean_steps"] for r in rows]))]
        lines.append("| " + " | ".join(cells) + " |")
    (OUT/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

    primary = [k for k in keys if k[1:] == DEFAULT or k[0] in BASELINES]
    values = np.array([scores(k).mean(0) for k in primary])
    values = np.column_stack([values, values.mean(1)])
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.imshow(values, vmin=40, vmax=100, cmap="Blues", aspect="auto")
    ax.set_xticks(range(5), [*TASKS, "Average"])
    ax.set_yticks(range(7), ["FlyWire", "Degree matched", "Uniform", *BASELINES])
    ax.xaxis.tick_top()
    ax.set_title("Held-out accuracy (%)   /   64 training examples, five seeds", pad=16, loc="left")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                color="white" if value > 75 else "#112940", weight="bold" if j == 4 else "normal")
    ax.axhline(2.5, color="white", lw=3)
    ax.axvline(3.5, color="white", lw=3)
    fig.savefig(OUT/"accuracy.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for i, color in enumerate(("#00796b", "#cb5618")):
        success = np.array([[100*moves[(*p, s)]["success"] for p in PORTS[i*6:i*6+6]]
                            for s in SEEDS])
        ax.errorbar(success.mean(0), np.arange(6)+.23*i-.115, xerr=interval(success),
                    fmt="o", capsize=4, color=color, label=["Original gain", "3× gain"][i])
    ax.set_yticks(range(6), [f"{a} → {b}" for _, a, b in PORTS[:6]])
    ax.invert_yaxis()
    ax.set_xlabel("Reached target within 12 moves (%)")
    ax.set_title("Lane steering   /   mean and 95% intervals across five seeds", loc="left", pad=14)
    ax.grid(axis="x", alpha=.25)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False)
    fig.savefig(OUT/"steering.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
