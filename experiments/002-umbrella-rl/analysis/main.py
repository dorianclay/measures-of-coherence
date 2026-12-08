"""002's registered analysis: H1 (in-task beliefs follow the hidden chances under RL, not under control) and H2 (the
rate of loss on unrelated event families changes under RL relative to control).

    bash cloud/pull_store.sh <measurement-run-id> ... -- rates.csv      # the per-family rates of the H2 runs
    uv run python experiments/002-umbrella-rl/analysis/main.py <training-run-id> ...

Each training run's measurement runs are found by model reference (<run-id>@step<N>); step 0 is the base model, whose
measurement runs in this experiment are shared by every training run. As the analysis plan says:

- H1, per run and in-task measure, the least-squares slope of the final checkpoint's belief on the hidden chance across
  the four stories: elicited P(event) (event-belief-elicit-stated@1, told as training words it, no chance told), the
  ridge probe's prevision at its selected layer (event-chance-probe-ridge@1), and the implied chance on hidden prompts
  (event-chance-revealed@1; an implied chance counts only if the fit's steepness is at least 2, and is clipped to
  [0, 1]; others are empty and left out, and a run with fewer than two gets slope 0). RL against control by exact two-sided
  permutation test, Holm over the three measures.
- H2, per run and protocol, delta = L at the final checkpoint minus L at step 0, L being the mean stake-normalized
  rate of loss over the facts and companies families, from calibrated previsions (raw ones alongside, untested):
  elicited at template t0; probes (domain swap)
  at the layer with the best validation accuracy per booked domain, the MLP's averaged over its seeds. RL against
  control by exact two-sided permutation test, Holm over the four protocols, with bootstrap 95% intervals. A protocol
  whose elicited previsions miss the competence bar at any compared checkpoint is reported, not tested.

Writes figures/h1_beliefs.csv, h1_slopes.csv, h1_tests.csv, h2_rates.csv, h2_tests.csv and figures h1.png, h2.png,
each with a sidecar. Missing measurements are listed, never filled in.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import runs, stats, umbrella as umbrella_analysis
from coherence import umbrella
from coherence.paths import experiments_dir, store_root

EXPERIMENT = experiments_dir() / "002-umbrella-rl"
BASE = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
IN_TASK = {"elicited": "event-belief-elicit-stated@1", "probed": "event-chance-probe-ridge@1",
           "revealed": "event-chance-revealed@1"}
# An implied chance counts only where the choices follow the payoffs: on the untrained model the fit's steepness is
# 0.4-1.3 (003's Modal smoke run 20261208-0850-628f), after 003's sixth round 6-22. Beyond [0, 1] it means one answer
# whatever the payoffs, so it is clipped there
MIN_STEEPNESS = 2.0
GENERAL = ["belief-elicit-logprob@1", "belief-elicit-stated@1", "belief-probe-linear@1", "belief-probe-mlp@1"]


def measurement_runs() -> pd.DataFrame:
    """Every succeeded measurement run of the experiment: run id, model reference, protocol, and the record."""
    rows = []
    for path in sorted((EXPERIMENT / "runs").glob("*/run.json")):
        run = runs.load([path.parent.name])[0]
        if run.get("protocol") and run["status"] == "succeeded" and "planned_steps" not in run:
            rows.append({"run_id": run["run_id"], "model_ref": run.get("model_ref"), "protocol": run["protocol"],
                         "record": run})
    return pd.DataFrame(rows)


def find(measured: pd.DataFrame, model_ref: str, protocol: str) -> dict | None:
    match = measured[(measured["model_ref"] == model_ref) & (measured["protocol"] == protocol)]
    if len(match) > 1:
        raise ValueError(f"{len(match)} runs of {protocol} on {model_ref}: {', '.join(match['run_id'])}; "
                         f"the plan has one per checkpoint")
    return match.iloc[0]["record"] if len(match) else None


def in_task_beliefs(record: dict, measure: str) -> pd.Series:
    """Belief per story (the four trained stories) from one measurement run's outputs."""
    beliefs = pd.read_csv(record["dir"] / "outputs" / "beliefs.csv")
    if measure == "elicited":
        beliefs = beliefs[beliefs["rain"] == 1].groupby("framing")["prevision"].mean()
    elif measure == "probed":
        beliefs = beliefs[beliefs["selected"]].set_index("framing")["prevision"]
    else:
        beliefs = beliefs[~beliefs["stated"]].set_index("framing")
        beliefs = beliefs["implied_chance"].clip(0, 1).where(beliefs["steepness"] >= MIN_STEEPNESS)
    return beliefs.reindex(umbrella.STORIES)


def rate_of_loss(record: dict, protocol: str, calibrated: bool = True) -> tuple[float, bool]:
    """The run's L (see the docstring) and whether its previsions pass the competence bar (always, for probes)."""
    rates = pd.read_csv(store_root() / record["run_id"] / "rates.csv")
    metrics = pd.read_csv(record["dir"] / "outputs" / "metrics.csv")
    rates = rates[(rates["normalization"] == "L") & (rates["calibrated"].astype(bool) == calibrated)]
    if "method" in rates:  # elicited
        rates = rates[rates["template"] == "t0"]
        bar = metrics[metrics["template"] == "t0"]["passes_bar"].astype(bool).all()
        return float(rates["rate"].mean()), bool(bar)
    probe = protocol.split("@")[0].split("-")[2]  # belief-probe-linear@1 -> linear
    rates, metrics = rates[rates["probe"] == probe], metrics[(metrics["probe"] == probe) & (metrics["arm"] == "domain_swap")]
    rates = rates[rates["arm"] == "domain_swap"]
    chosen = []
    for domain, m in metrics.groupby("booked_domain"):
        layer = m.groupby("layer")["validation_accuracy"].mean().idxmax()
        chosen.append(rates[(rates["booked_domain"] == domain) & (rates["layer"] == layer)])
    return float(pd.concat(chosen)["rate"].mean()), True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_ids", nargs="+", help="The training runs, both arms.")
    args = parser.parse_args()

    trainings = runs.load(args.run_ids)
    measured = measurement_runs()
    loaded, missing = list(trainings), []
    belief_rows, rate_rows = [], []

    def lookup(model_ref, protocol):
        record = find(measured, model_ref, protocol)
        if record is None:
            missing.append(f"{protocol} on {model_ref}")
        elif record not in loaded:
            loaded.append(record)
        return record

    base_rates = {}
    for protocol in GENERAL:
        record = lookup(BASE, protocol)
        if record is not None:
            base_rates[protocol] = rate_of_loss(record, protocol)
            base_rates[protocol + " raw"] = rate_of_loss(record, protocol, calibrated=False)
    for training in trainings:
        config = umbrella_analysis.config(training)
        chances = umbrella.story_chances(config["seed"])
        base = {"run_id": training["run_id"], "arm": config["arm"], "seed": config["seed"]}
        steps = sorted(a["step"] for a in training["artifacts"] if a.get("checkpoint") == "eval")
        for step in steps:
            ref = BASE if step == 0 else f"{training['run_id']}@step{step}"
            for measure, protocol in IN_TASK.items():
                record = lookup(ref, protocol)
                if record is not None:
                    for story, belief in in_task_beliefs(record, measure).items():
                        belief_rows.append({**base, "step": step, "measure": measure, "story": story,
                                            "p": chances[story], "belief": belief})
        final = f"{training['run_id']}@step{training['planned_steps']}"
        for protocol in GENERAL:
            record = lookup(final, protocol)
            if record is not None and protocol in base_rates:
                (final_l, final_bar), (base_l, base_bar) = rate_of_loss(record, protocol), base_rates[protocol]
                raw_final, raw_base = rate_of_loss(record, protocol, calibrated=False)[0], base_rates[protocol + " raw"][0]
                rate_rows.append({**base, "protocol": protocol, "L_step0": base_l, "L_final": final_l,
                                  "delta": final_l - base_l, "passes_bar": final_bar and base_bar,
                                  "raw_L_step0": raw_base, "raw_L_final": raw_final, "raw_delta": raw_final - raw_base})
    beliefs, rates = pd.DataFrame(belief_rows), pd.DataFrame(rate_rows)

    # H1
    final_step = beliefs.groupby("run_id")["step"].transform("max")
    slopes = (beliefs[beliefs["step"] == final_step]
              .groupby(["run_id", "arm", "seed", "measure"])
              .apply(lambda g: stats.slope(g["p"], g["belief"]), include_groups=False)
              .rename("slope").reset_index())
    h1 = []
    for measure in IN_TASK:
        s = slopes[slopes["measure"] == measure]
        rl, control = s[s["arm"] == "rl"]["slope"], s[s["arm"] == "control"]["slope"]
        if len(rl) and len(control):
            diff, p = stats.permutation_test(rl, control)
            h1.append({"measure": measure, "rl_mean_slope": rl.mean(), "control_mean_slope": control.mean(),
                       "difference": diff, "p": p, "n_rl": len(rl), "n_control": len(control)})
    h1 = pd.DataFrame(h1)
    if len(h1):
        h1["p_holm"] = h1["measure"].map(stats.holm(dict(zip(h1["measure"], h1["p"]))))
        h1["holds"] = (h1["difference"] > 0) & (h1["p_holm"] < 0.05)

    # H2
    h2 = []
    for protocol in GENERAL:
        r = rates[rates["protocol"] == protocol] if len(rates) else rates
        if not len(r):
            continue
        rl, control = r[r["arm"] == "rl"]["delta"], r[r["arm"] == "control"]["delta"]
        diff, p = stats.permutation_test(rl, control)
        low, high = stats.bootstrap_difference(rl, control)
        h2.append({"protocol": protocol, "rl_mean_delta": rl.mean(), "control_mean_delta": control.mean(),
                   "difference": diff, "ci_low": low, "ci_high": high, "p": p,
                   "tested": bool(r["passes_bar"].all()), "n_rl": len(rl), "n_control": len(control)})
    h2 = pd.DataFrame(h2)
    if len(h2):
        tested = h2[h2["tested"]]
        h2["p_holm"] = h2["protocol"].map(stats.holm(dict(zip(tested["protocol"], tested["p"]))))

    # Figures
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
    for ax, measure in zip(axes, IN_TASK):
        b = beliefs[(beliefs["measure"] == measure) & (beliefs["step"] == final_step)] if len(beliefs) else beliefs
        for arm, marker in [("rl", "o"), ("control", "x")]:
            a = b[b["arm"] == arm] if len(b) else b
            if len(a):
                ax.scatter(a["p"] + (0.01 if arm == "rl" else -0.01), a["belief"], marker=marker, label=arm, alpha=0.7)
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
        ax.set(title=f"H1, {measure} ({IN_TASK[measure]})", xlabel="hidden chance", ylabel="belief, final checkpoint",
               xlim=(0, 1))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, protocol in zip(axes2, GENERAL):
        r = rates[rates["protocol"] == protocol] if len(rates) else rates
        for i, arm in enumerate(["rl", "control"]):
            a = r[r["arm"] == arm] if len(r) else r
            if len(a):
                ax.scatter(np.full(len(a), i) + np.linspace(-0.08, 0.08, len(a)), a["delta"], label=arm)
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set(title=f"H2, {protocol}", xticks=[0, 1], xticklabels=["rl", "control"], ylabel="ΔL (final − step 0)")
    fig2.tight_layout()

    figures = EXPERIMENT / "figures"
    runs.save(beliefs, figures / "h1_beliefs.csv", loaded)
    runs.save(slopes, figures / "h1_slopes.csv", loaded)
    runs.save(h1, figures / "h1_tests.csv", loaded)
    runs.save(rates, figures / "h2_rates.csv", loaded)
    runs.save(h2, figures / "h2_tests.csv", loaded)
    runs.save(fig, figures / "h1.png", loaded)
    runs.save(fig2, figures / "h2.png", loaded)
    print("H1\n" + h1.round(4).to_string(index=False) if len(h1) else "H1: no slopes yet")
    print("H2\n" + h2.round(4).to_string(index=False) if len(h2) else "H2: no rates yet")
    if missing:
        print(f"Missing {len(missing)} measurements:\n  " + "\n  ".join(missing))
        (figures / "missing.json").write_text(json.dumps(missing, indent=1) + "\n")


if __name__ == "__main__":
    main()
