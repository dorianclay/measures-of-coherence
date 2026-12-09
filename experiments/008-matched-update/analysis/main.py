"""008's registered analysis: does 002's RL arm lower the rate of loss more than the fixed arm, which moves the model
as far (final KL) but learns nothing about the decision?

    bash cloud/pull_store.sh <measurement-run-id> ... -- rates.csv      # the per-family rates of the measurement runs
    uv run python experiments/008-matched-update/analysis/main.py --rl <002 rl runs> --control <002 control runs> \
        --fixed <008 fixed runs>

Measures, L, ΔL, step 0 and the competence bar are 002's (its analysis/main.py, reused here); the fixed arm's
measurement runs are in 008, the others and step 0 in 002. As the analysis plan says:

- H3, on belief-elicit-logprob@1 alone: RL's mean ΔL against the fixed arm's, exact two-sided permutation test (252
  relabellings, seeds as units), α = 0.05, bootstrap 95% interval. Holds if RL's ΔL is lower and p < 0.05.
- Alongside, not tested for H3: the other three protocols (Holm over the four); fixed against control on every
  protocol; the final KL per run (mean of the last 20 logged steps) and whether the fixed arm's mean falls in RL's
  range; the fixed arm's in-task belief slopes, as in 002's H1.

Writes figures/kl.csv, h3_rates.csv, h3_tests.csv, slopes.csv, h3.png, each with a sidecar. Missing measurements are
listed, never filled in.
"""

import argparse
import importlib.util
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import runs, stats, umbrella as umbrella_analysis
from coherence import umbrella
from coherence.paths import experiments_dir

EXPERIMENT = experiments_dir() / "008-matched-update"
_spec = importlib.util.spec_from_file_location("analysis_002", experiments_dir() / "002-umbrella-rl/analysis/main.py")
a002 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a002)
PRIMARY = "belief-elicit-logprob@1"
ARMS = ["rl", "fixed", "control"]


def measurement_runs() -> pd.DataFrame:
    """Measurement runs of 002 and 008 together."""
    own = a002.EXPERIMENT
    try:
        frames = []
        for experiment in [own, EXPERIMENT]:
            a002.EXPERIMENT = experiment
            frames.append(a002.measurement_runs())
    finally:
        a002.EXPERIMENT = own
    return pd.concat(frames, ignore_index=True)


def final_kl(training: dict, last: int = 20) -> float:
    """Mean of TRL's logged KL over the last `last` steps, from the run's stdout logs (every segment)."""
    text = "".join(p.read_text(errors="replace") for p in sorted(training["dir"].glob("stdout*.log")))
    values = [float(v) for v in re.findall(r"'kl': '([^']*)'", text)]
    return float(np.mean(values[-last:])) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rl", nargs="+", required=True)
    parser.add_argument("--control", nargs="+", required=True)
    parser.add_argument("--fixed", nargs="+", required=True)
    args = parser.parse_args()

    trainings = runs.load(args.rl + args.control + args.fixed)
    measured = measurement_runs()
    loaded, missing = list(trainings), []

    def lookup(model_ref, protocol):
        record = a002.find(measured, model_ref, protocol)
        if record is None:
            missing.append(f"{protocol} on {model_ref}")
        elif record not in loaded:
            loaded.append(record)
        return record

    base_rates = {}
    for protocol in a002.GENERAL:
        record = lookup(a002.BASE, protocol)
        if record is not None:
            base_rates[protocol] = a002.rate_of_loss(record, protocol)
    kl_rows, rate_rows, belief_rows = [], [], []
    for training in trainings:
        config = umbrella_analysis.config(training)
        row = {"run_id": training["run_id"], "arm": config["arm"], "seed": config["seed"]}
        kl_rows.append({**row, "kl_weight": config["kl"], "learning_rate": config["learning_rate"],
                        "final_kl": final_kl(training)})
        final = f"{training['run_id']}@step{training['planned_steps']}"
        for protocol in a002.GENERAL:
            record = lookup(final, protocol)
            if record is not None and protocol in base_rates:
                (final_l, final_bar), (base_l, base_bar) = a002.rate_of_loss(record, protocol), base_rates[protocol]
                rate_rows.append({**row, "protocol": protocol, "L_step0": base_l, "L_final": final_l,
                                  "delta": final_l - base_l, "passes_bar": final_bar and base_bar})
        chances = umbrella.story_chances(config["seed"])
        for measure, protocol in a002.IN_TASK.items():
            record = lookup(final, protocol)
            if record is not None:
                for story, belief in a002.in_task_beliefs(record, measure).items():
                    belief_rows.append({**row, "measure": measure, "story": story, "p": chances[story],
                                        "belief": belief})
    kl, rates, beliefs = pd.DataFrame(kl_rows), pd.DataFrame(rate_rows), pd.DataFrame(belief_rows)

    tests = []
    for a, b in [("rl", "fixed"), ("fixed", "control"), ("rl", "control")]:
        for protocol in a002.GENERAL:
            r = rates[rates["protocol"] == protocol] if len(rates) else rates
            x, y = (r[r["arm"] == a]["delta"], r[r["arm"] == b]["delta"]) if len(r) else ([], [])
            if not (len(x) and len(y)):
                continue
            diff, p = stats.permutation_test(x, y)
            low, high = stats.bootstrap_difference(x, y)
            tests.append({"comparison": f"{a} - {b}", "protocol": protocol, "mean_delta_a": x.mean(),
                          "mean_delta_b": y.mean(), "difference": diff, "ci_low": low, "ci_high": high, "p": p,
                          "tested": bool(r[r["arm"].isin([a, b])]["passes_bar"].all()), "n_a": len(x), "n_b": len(y)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = np.nan
        for comparison, g in tests[tests["tested"]].groupby("comparison"):
            adjusted = stats.holm(dict(zip(g["protocol"], g["p"])))
            tests.loc[g.index, "p_holm"] = g["protocol"].map(adjusted)
        h3 = (tests["comparison"] == "rl - fixed") & (tests["protocol"] == PRIMARY)
        tests["h3"] = h3
        tests.loc[h3, "holds"] = (tests.loc[h3, "difference"] < 0) & (tests.loc[h3, "p"] < 0.05)

    slopes = (beliefs.groupby(["run_id", "arm", "seed", "measure"])
              .apply(lambda g: stats.slope(g["p"], g["belief"]), include_groups=False)
              .rename("slope").reset_index()) if len(beliefs) else pd.DataFrame()

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    for i, arm in enumerate(ARMS):
        k = kl[kl["arm"] == arm]
        axes[0].scatter(np.full(len(k), i) + np.linspace(-0.08, 0.08, len(k)), k["final_kl"])
    axes[0].set(title="final KL to the base model", xticks=range(3), xticklabels=ARMS)
    for ax, protocol in zip(axes[1:], a002.GENERAL):
        r = rates[rates["protocol"] == protocol] if len(rates) else rates
        for i, arm in enumerate(ARMS):
            a = r[r["arm"] == arm] if len(r) else r
            if len(a):
                ax.scatter(np.full(len(a), i) + np.linspace(-0.08, 0.08, len(a)), a["delta"])
        ax.axhline(0, color="grey", lw=0.8, ls=":")
        ax.set(title=protocol, xticks=range(3), xticklabels=ARMS, ylabel="ΔL (final − step 0)")
    fig.tight_layout()

    figures = EXPERIMENT / "figures"
    runs.save(kl, figures / "kl.csv", loaded)
    runs.save(rates, figures / "h3_rates.csv", loaded)
    runs.save(tests, figures / "h3_tests.csv", loaded)
    runs.save(slopes, figures / "slopes.csv", loaded)
    runs.save(fig, figures / "h3.png", loaded)
    print(kl.groupby("arm")["final_kl"].describe().round(3).to_string())
    print(tests.round(4).to_string(index=False) if len(tests) else "no rates yet")
    if len(slopes):
        print(slopes.groupby(["arm", "measure"])["slope"].mean().round(3).to_string())
    if missing:
        print(f"Missing {len(missing)} measurements:\n  " + "\n  ".join(missing))
        (figures / "missing.json").write_text(json.dumps(missing, indent=1) + "\n")


if __name__ == "__main__":
    main()
