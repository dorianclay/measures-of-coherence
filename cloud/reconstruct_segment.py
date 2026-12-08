"""Rebuild the record of a training segment that ran to completion on Modal but whose run.json was never saved back
(before 2026-12-08, cloud/app.py saved only run directories a job created, not one it resumed).

    uv run modal run cloud/app.py::shell --no-gpu --command \
        'uv run python cloud/reconstruct_segment.py <run-id> --sha <commit> --started <iso> --finished <iso> \
         --task <ta-...> --from-step <N> --drift-reason "<as given to --allow-drift>"'

Runs next to the store, so the artifacts the segment wrote are listed by the recorder's own manifest code
(coherence.runs.manifest_entry): the eval checkpoints not yet in the record, the latest resume state and the rewards
log. The segment is marked reconstructed, with where each of its fields came from. Refuses unless the run's planned
final eval checkpoint is in the store.
"""

import argparse
import json

from coherence import runs
from coherence.hashing import sha256
from coherence.paths import repo_root, store_root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id")
    parser.add_argument("--sha", required=True)
    parser.add_argument("--started", required=True)
    parser.add_argument("--finished", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--from-step", type=int, required=True)
    parser.add_argument("--drift-reason", required=True)
    args = parser.parse_args()

    run_dir = runs.find(args.run_id)
    run = runs.read(run_dir)
    store = store_root() / args.run_id
    final = store / "eval" / f"step{run['planned_steps']}"
    if not final.exists():
        raise SystemExit(f"{final} isn't in the store, so the segment didn't complete; nothing to reconstruct")
    if run["segments"][-1].get("reconstructed") or run.get("step") == run["planned_steps"]:
        raise SystemExit(f"{args.run_id} is already complete in its record")

    known = {a["path"] for a in run["artifacts"]}
    added = []
    for path in sorted((store / "eval").iterdir(), key=lambda p: int(p.name.removeprefix("step"))):
        entry = runs.manifest_entry(path)
        if entry["path"] not in known:
            added.append({**entry, "checkpoint": "eval", "step": int(path.name.removeprefix("step"))})
    resume_step = json.loads((store / "resume" / "trainer_state.json").read_text())["global_step"]
    resume = {**runs.manifest_entry(store / "resume", hashed=False), "checkpoint": "resume", "step": resume_step}
    rewards = runs.manifest_entry(store / "rewards.jsonl")
    run["artifacts"] = ([a for a in run["artifacts"] if a.get("checkpoint") != "resume"
                         and a["path"] != rewards["path"]] + added + [resume, rewards])

    run["segments"].append({
        "git": {"sha": args.sha, "dirty": False}, "uv_lock_sha256": sha256(repo_root() / "uv.lock"),
        "host": "modal", "gpus": ["NVIDIA L40S"], "slurm_job_id": None, "modal_task_id": args.task,
        "started": args.started, "steps": [args.from_step, run["planned_steps"]], "finished": args.finished,
        "exit_code": 0,
        "drift": {"reason": args.drift_reason, "changed": ["commit"], "deviation": True},
        "reconstructed": {
            "on": "2026-12-08", "by": "Claude, under the author's standing grant",
            "why": "The segment ran to completion on Modal, but cloud/app.py saved only run directories a job created, "
                   "so this resumed run's record was never saved back; fixed the same day.",
            "sources": {"artifacts": "the store, by coherence.runs.manifest_entry",
                        "started, drift": "the job's Modal log (the recorder's drift warning)",
                        "finished": "the job's Modal log (the trainer's final train_runtime line)",
                        "exit_code": "the job's exit code, and the store's final eval checkpoint",
                        "git": "the job's launch commit; the tree is clean by construction on Modal",
                        "gpus, uv_lock_sha256": "the job's function (L40S) and the unchanged uv.lock"}}})
    run["step"] = run["planned_steps"]
    run["status"] = "succeeded"
    runs.write(run_dir, run)
    print(f"{args.run_id}: segment {len(run['segments'])} reconstructed, {len(added)} eval checkpoint(s) added: "
          f"{[a['step'] for a in added]}")


if __name__ == "__main__":
    main()
