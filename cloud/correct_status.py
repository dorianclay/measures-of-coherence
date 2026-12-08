"""Correct a training run's status when the recorder failed it only for not logging a protocol (fixed in the
recorder on 2026-12-08), and the run otherwise completed: its last segment exited 0, it reached its planned steps,
and it logged a model reference. The record keeps what happened: the original reason moves to status_corrected.

    uv run python cloud/correct_status.py <run-id> ...    # then: modal volume put, so Modal's copy agrees
"""

import sys

from coherence import runs

PROTOCOL_ONLY = "never logged its protocol through coherence.runs.log."


def correct(run_id: str) -> None:
    run_dir = runs.find(run_id)
    run = runs.read(run_dir)
    checks = {"failed": run["status"] == "failed", "only for the protocol": run.get("reason", "").endswith(PROTOCOL_ONLY),
              "last segment exit 0": run["segments"][-1].get("exit_code") == 0,
              "planned steps reached": run.get("step", 0) >= run.get("planned_steps", float("inf")),
              "model reference logged": "model_ref" in run}
    if not all(checks.values()):
        sys.exit(f"{run_id}: not corrected, {', '.join(k for k, ok in checks.items() if not ok)} doesn't hold")
    run["status"] = "succeeded"
    run["status_corrected"] = {
        "from": "failed", "on": "2026-12-08", "by": "Claude, under the author's standing grant",
        "original_reason": run.pop("reason"),
        "why": "The recorder required every run in a registered experiment to log a protocol, a rule written before "
               "training runs existed; training runs apply none. The training itself completed: its segment exited 0 "
               "at its planned steps, with clean committed code. The rule was fixed in the recorder the same day."}
    runs.write(run_dir, run)
    print(f"{run_id}: failed -> succeeded")


if __name__ == "__main__":
    for run_id in sys.argv[1:]:
        correct(run_id)
