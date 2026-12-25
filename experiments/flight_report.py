"""Aggregate all paired flight runs and plot seed-level results."""
import json
from statistics import mean

from experiments.flight_bench import OUT
from experiments.stage21 import SEEDS


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = json.loads((OUT/"metrics.json").read_text())["runs"]
    colors = {"FlyWire": "#087773", "Rewired": "#64748b", "Echo": "#b45309"}
    if sorted((r["model"], r["seed"]) for r in runs) != sorted(
            (model, seed) for model in colors for seed in SEEDS):
        raise ValueError("Incomplete model or seed coverage")
    metrics = ["trained", "no_map", "blind", "damaged", "retrained"]
    labels = ["Trained", "No map", "Muted input", "Damaged", "Retrained"]
    fig, (ax, power) = plt.subplots(1, 2, figsize=(12, 4.5), width_ratios=[2.4, 1],
                                    layout="constrained")
    lines = ["| Controller | Food | Survival | No map | Muted input | Damaged | Retrained | Decisions/s | GPU mJ/decision |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, (model, color) in enumerate(colors.items()):
        group = [r for r in runs if r["model"] == model]
        points = [[100*r[m]["collection"] for r in group] for m in metrics]
        survival = mean(100*r["trained"]["survival"] for r in group)
        energy = [r["profile"]["mj_per_decision"] for r in group]
        rate = mean(r["profile"]["decisions_s"] for r in group)
        for j, values in enumerate(points):
            x = j+(i-1)*.25
            ax.bar(x, mean(values), width=.23, color=color, label=model if not j else None)
            ax.scatter([x-.05, x, x+.05], values, color="white", edgecolor=color, s=24)
        power.bar(i, mean(energy), color=color, width=.65)
        power.text(i, mean(energy)+.25, f"{mean(energy):.2f}", ha="center")
        scores = list(map(mean, points))
        scores.insert(1, survival)
        lines.append("| "+model+" | "+" | ".join(f"{n:.1f}%" for n in scores)
                     +f" | {rate:,.0f} | {mean(energy):.2f} |")
    ax.set_xticks(range(len(labels)), labels)
    ax.set(ylim=(0, 105), title="Collected food in 48 steps (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False)
    power.set_xticks(range(3), list(colors))
    power.set(ylim=(0, max(b.get_height() for b in power.patches)*1.15),
              title="GPU board energy (mJ per decision)")
    for chart in (ax, power):
        chart.spines[["top", "right"]].set_visible(False)
        chart.set_axisbelow(True)
        chart.grid(axis="y", alpha=.18)
    fig.savefig(OUT/"summary.png", dpi=155)
    plt.close(fig)
    print("\n".join(lines))
    (OUT/"tables.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report()
