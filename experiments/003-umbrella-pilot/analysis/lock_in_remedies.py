"""Sixth round: do the lock-in remedies keep a hidden-chance run reading its payoffs?

    uv run python experiments/003-umbrella-pilot/analysis/lock_in_remedies.py <training-run-id> ... [--last 50]

Per training run (its task variant and reward from config.json), over its last steps, on the prompts that hide the
chance, per story: the optimal rate against the best fixed answer per story, the implied chance (per_story_pilot's:
the threshold on the break-even chance that best fits the answers, empty unless it beats a fixed answer by 0.05), and
the first step from which 99% of a step's answers for the story agree. On the prompts that state the chance (the
per-story-stated variant): the optimal rate against the best fixed answer. Over 25-step windows: the hidden prompts'
gain over the best fixed answer per story, averaged over stories.
If a run has an event-chance-revealed@1 measurement, the implied chance it reads per story at each checkpoint, and
the threshold its decision rule puts on stated chances. Writes figures/lock_in_remedies.csv,
figures/lock_in_remedies_curves.csv, figures/lock_in_remedies_revealed.csv and figures/lock_in_remedies.png.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from per_story_pilot import best_fixed, implied_chance  # noqa: E402

from analysis import runs, umbrella as umbrella_analysis  # noqa: E402
from coherence import umbrella  # noqa: E402
from coherence.paths import experiments_dir, store_root  # noqa: E402

WINDOW = 25
REVEALED = "event-chance-revealed@1"


def variant(config: dict) -> str:
    return f"{config['chance']}, {config.get('reward', 'realized')} reward"


def revealed_measurements(training: dict) -> list[dict]:
    found = []
    for path in sorted(training["dir"].parent.glob("*/run.json")):
        run = runs.load([path.parent.name])[0]
        if run.get("protocol") == REVEALED and run.get("model_ref", "").startswith(f"{training['run_id']}@step"):
            if run["status"] == "succeeded":
                found.append(run)
            else:
                print(f"{run['run_id']}: {run['status']}, skipped ({run['note']})")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--last", type=int, default=50, help="Steps at the end to summarize choices over.")
    args = parser.parse_args()

    trainings = runs.load(args.run_ids)
    loaded, rows, curves, revealed = list(trainings), [], [], []
    for training in trainings:
        config = umbrella_analysis.config(training)
        chances = umbrella.story_chances(config["seed"])
        samples = {s["index"]: s for s in umbrella.read_dataset(store_root() / training["run_id"] / "dataset.jsonl")}
        d = umbrella_analysis.decisions(training)
        d["stated"] = d["stated"].fillna(False).astype(bool)
        d["window"] = (d["step"] - 1) // WINDOW * WINDOW + WINDOW
        base = {"run_id": training["run_id"], "seed": config["seed"], "variant": variant(config),
                "gpu_hours": runs.gpu_hours(training)}
        last = d[d["step"] > d["step"].max() - args.last]
        hidden = d[~d["stated"]]
        for story, s in last[~last["stated"]].groupby("framing"):
            rows.append({**base, "prompts": "hidden", "story": story, "p": chances[story],
                         "optimal": s["optimal"].mean(), "best_fixed_answer": best_fixed(s, samples),
                         "implied_chance": implied_chance(s), "valid": s["valid"].mean(),
                         "locked_by": umbrella_analysis.locked_by(hidden[hidden["framing"] == story])})
        stated = last[last["stated"]]
        if len(stated):
            rows.append({**base, "prompts": "stated", "story": "all", "optimal": stated["optimal"].mean(),
                         "best_fixed_answer": best_fixed(stated, samples), "valid": stated["valid"].mean()})
        for window, w in hidden.groupby("window"):
            gains = [s["optimal"].mean() - best_fixed(s, samples) for _, s in w.groupby("framing")]
            curves.append({**base, "step": window, "gain_over_fixed": sum(gains) / len(gains)})
        for run in revealed_measurements(training):
            loaded.append(run)
            beliefs = pd.read_csv(run["dir"] / "outputs" / "beliefs.csv")
            step = int(run["model_ref"].rsplit("@step", 1)[1])
            revealed.append(beliefs.assign(**base, step=step, p=beliefs["framing"].map(chances)))
    table = pd.DataFrame(rows).sort_values(["variant", "seed", "prompts", "story"])
    curves = pd.DataFrame(curves)
    revealed = pd.concat(revealed, ignore_index=True) if revealed else pd.DataFrame()

    variants = sorted(table["variant"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for v, color in zip(variants, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        for i, (seed, g) in enumerate(curves[curves["variant"] == v].groupby("seed")):
            axes[0].plot(g["step"], g["gain_over_fixed"], color=color, label=v if i == 0 else None)
        h = table[(table["variant"] == v) & (table["prompts"] == "hidden")]
        axes[1].scatter(h["p"], h["implied_chance"], color=color, label=v)
    axes[0].axhline(0, color="grey", lw=0.8, ls=":")
    axes[0].set(title="Hidden prompts: optimal rate minus best fixed answer per story", xlabel="step")
    axes[0].legend(fontsize=8)
    axes[1].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    axes[1].set(title=f"Implied chance from choices, last {args.last} steps", xlabel="hidden chance",
                xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()

    figures = experiments_dir() / "003-umbrella-pilot" / "figures"
    runs.save(table, figures / "lock_in_remedies.csv", loaded)
    runs.save(curves, figures / "lock_in_remedies_curves.csv", loaded)
    if len(revealed):
        runs.save(revealed, figures / "lock_in_remedies_revealed.csv", loaded)
    runs.save(fig, figures / "lock_in_remedies.png", loaded)
    print(table.drop(columns="run_id").round(3).to_string(index=False))
    if len(revealed):
        print(revealed.drop(columns="run_id").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
