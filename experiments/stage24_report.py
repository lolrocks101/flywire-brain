"""Validate completed runs and summarize independent training seeds."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.stage21 import OUT, SEEDS
from experiments.stage23 import MODELS


def load(key):
    return json.loads((OUT/f"{key}.json").read_text())


def main():
    trials, pairs, profile = map(load, ["continual", "pairs", "profile"])
    modes = ("team", "muted", "shuffle", "compete")
    for rows, key, names in [(trials, "model", MODELS), (pairs, "mode", modes)]:
        required = {(s, m) for s in SEEDS for m in names}
        if len(rows) != len(required) or required != {(r["seed"], r[key]) for r in rows}:
            raise ValueError("Missing or duplicate evaluations")
    if {r["seed"] for r in profile} != set(SEEDS):
        raise ValueError("Incomplete GPU profile")

    def score(phase, key="success", model="FlyWire"):
        return 100*np.mean([r[phase][key] for r in trials if r["model"] == model])

    def pair(mode, key):
        return np.mean([r[key] for r in pairs if r["mode"] == mode], axis=0)

    text = ["# Stages 21–24 results", "", "Three-seed means (%) for the solo task.",
            "", "| Agent | Sparse | Dense transfer | Dense trained | Initially hidden | Survived | Sparse before replay | Sparse after replay |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        vals = [score(k, model=name) for k in ("initial", "transfer", "adapted")]
        vals += [score("adapted", k, name) for k in ("hidden", "survival")]
        vals += [score(k, model=name) for k in ("before_sleep", "retained")]
        text.append("| "+name+" | "+" | ".join(f"{v:.1f}" for v in vals)+" |")
    text += ["", "## FlyWire damage and recovery", "",
             "| Seed | Before | Damage | +768 episodes | +3,072 episodes | Changed edges |",
             "|---|---:|---:|---:|---:|---:|"]
    phases = ("retained", "damaged", "recovered", "extended")
    for r in trials:
        if r["model"] == "FlyWire":
            values = " | ".join(f"{100*r[k]['success']:.1f}" for k in phases)
            text.append(f"| {r['seed']} | {values} | {r['changed_edges']} |")
    text += ["| Mean | "+" | ".join(f"{score(k):.1f}" for k in phases)+" | — |",
             "", "## Pair outcomes", "",
             "| Condition | Both items (%) | Survival (%) | Items per fly A / B |",
             "|---|---:|---:|---:|"]
    for mode in modes:
        a, b = pair(mode, "by_agent")
        text.append(f"| {mode} | {100*pair(mode, 'both_food'):.1f} | {100*pair(mode, 'survival'):.1f} | {a:.2f} / {b:.2f} |")
    text += ["", "## Single-agent GPU profile", ""]
    for k in ("decisions_per_second", "ms", "millijoules", "mean_watts", "peak_mib"):
        text.append(f"- {k} mean {np.mean([r[k] for r in profile]):.2f}")
    sensory = [score(k) for k in ("adapted", "no_vision", "no_odor", "blind")]
    text += ["", "Dense collection with both senses, odor only, vision only and neither (%)",
             "", " / ".join(f"{v:.1f}" for v in sensory)]
    (OUT/"tables.md").write_text("\n".join(text)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, labels, values, title in [
        (axes[0], MODELS, [score("adapted", model=m) for m in MODELS], "Collected food on dense maps"),
        (axes[1], ["Both", "Odor only", "Vision only", "Neither"], sensory, "FlyWire sensory controls"),
        (axes[2], ["Messages", "Muted", "Shuffled", "Competition"],
         [100*pair(m, "both_food") for m in modes], "Pairs collecting both items")]:
        ax.barh(labels, values, color=["#006e68"]+["#6483a2"]*(len(labels)-1), height=.62)
        for i, v in enumerate(values):
            ax.text(v+1, i, f"{v:.1f}", va="center")
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Three-seed mean (%)")
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(OUT/"summary.png", dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for row in trials:
        if row["model"] == "FlyWire":
            ax.plot([100*row[k]["success"] for k in phases], "o-", color="#8299b0",
                    lw=1.4, ms=4, alpha=.7)
    means = [score(k) for k in phases]
    ax.plot(means, "o-", color="#006e68", lw=3)
    for i, value in enumerate(means):
        ax.annotate(f"{value:.1f}%", (i, value), xytext=(0, 12 if i != 1 else -20),
                    textcoords="offset points", ha="center", weight="bold", color="#00554f",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xticks(range(4), ["Before damage", "10% silenced", "+768 episodes", "+3,072 episodes"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Food collection (%)")
    ax.set_title("Recovery on sparse maps   /   mean and three individual seeds", loc="left")
    ax.set_xlabel("Additional training with the same cells silenced")
    ax.grid(axis="y", alpha=.16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"recovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
