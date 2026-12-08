"""Run recorded commands on Modal GPUs, as the cluster's sbatch files do.

    uv run modal run --detach cloud/app.py::main --jobs jobs.json    # every job in the file, in parallel; waits for all
    uv run modal run cloud/app.py::shell --command "nvidia-smi"  # one command, for checks (1-hour deadline)

A job file is a JSON list of {"name": ..., "command": "<bash>", "hours": <deadline, at most 23.5>, "gpu": "L40S" or null}. Each job
runs in its own container from /repo, a checkout of this repo's HEAD commit (never the working tree, so a run's
recorded git SHA is the code it ran; commit first). Typically the command is `uv run record --experiment NNN ...`.

Storage: the Modal Volume `coherence-store` is $COHERENCE_STORE (/store), shared by every job, and the Volume
`hf-cache` holds downloaded weights. Run records written under /repo/experiments/*/runs/ are copied to
/store/_records/ while the job runs and when it ends; each container starts by copying every saved record back, so
a measurement job can name another job's eval checkpoint (<run-id>@step<N>). `cloud/pull_records.sh` brings the
records into the local repo to commit.

Weights are read offline (HF_HUB_OFFLINE=1). Download a model into the cache once before its first jobs:
    uv run modal run cloud/app.py::shell --no-gpu --command \
        'HF_HUB_OFFLINE=0 uv run python -c "from huggingface_hub import snapshot_download as d; d(\"<id>\", revision=\"<commit>\")"'

The job's end (its timeout) is exported as COHERENCE_JOB_END_TIME, so `coherence.runs.out_of_time` stops a training
run in time to save resume state, as on slurm.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
STORE = "/store"
RECORDS = f"{STORE}/_records"

app = modal.App("measures-of-coherence")
store = modal.Volume.from_name("coherence-store", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True, version=2)

def git_snapshot() -> Path:
    """A copy of the repo's .git taken at launch, so commits made while the image builds can't break the build. In
    the container (where the image is already built) the path is never read."""
    if not modal.is_local():
        return Path("/nonexistent")
    import tempfile
    target = Path(tempfile.mkdtemp(prefix="coherence-git-")) / ".git"
    shutil.copytree(REPO / ".git", target)
    return target


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("uv")
    .env({"UV_PROJECT_ENVIRONMENT": "/opt/venv", "UV_FROZEN": "1", "UV_NO_DEV": "1"})
    # Dependencies first, so a code change doesn't reinstall them
    .add_local_file(REPO / "pyproject.toml", "/deps/pyproject.toml", copy=True)
    .add_local_file(REPO / "uv.lock", "/deps/uv.lock", copy=True)
    .run_commands("cd /deps && uv sync --no-install-project")
    .env({"HF_HOME": "/hf", "COHERENCE_STORE": STORE, "PYTHONUNBUFFERED": "1",
          # Jobs read weights from the hf-cache Volume and never download: concurrent downloads into one Volume
          # could corrupt it. Fill the cache first, once (see the docstring).
          "HF_HUB_OFFLINE": "1"})
    # Then the code: the repository's history, checked out at HEAD
    .add_local_dir(git_snapshot(), "/repo/.git", copy=True)
    .run_commands("git config --global --add safe.directory /repo",
                  "cd /repo && git reset --hard -q HEAD && uv sync")
)


def sync_records(source: Path, target: Path) -> None:
    """Copy every run directory under source's experiments/*/runs/ into the same place under target."""
    for run_dir in source.glob("experiments/*/runs/*"):
        if run_dir.is_dir():
            shutil.copytree(run_dir, target / run_dir.relative_to(source), dirs_exist_ok=True)


def run_job(command: str, hours: float) -> int:
    repo, records = Path("/repo"), Path(RECORDS)
    if records.exists():
        sync_records(records, repo)
    def snapshot() -> dict:
        return {p: (p / "run.json").read_bytes() if (p / "run.json").exists() else b""
                for p in repo.glob("experiments/*/runs/*")}

    before = snapshot()
    env = {**os.environ, "COHERENCE_JOB_END_TIME": str(int(time.time() + hours * 3600))}

    stop = threading.Event()

    def save():
        # Only the runs this job made or changed (a resumed run): the others are already saved, and rewriting them
        # could race another job's update
        target = Path("/tmp/new-records")
        shutil.rmtree(target, ignore_errors=True)
        for run_dir, record in snapshot().items():
            if before.get(run_dir) == record:
                continue
            shutil.copytree(run_dir, target / run_dir.relative_to(repo))
        if target.exists():
            sync_records(target, records)
        store.commit()

    def keep_saving():
        while not stop.wait(120):
            try:
                save()
            except Exception as error:  # a failed save must not stop the run; the final one says if it still fails
                print(f"[modal] saving records failed: {error}", flush=True)

    saver = threading.Thread(target=keep_saving, daemon=True)
    saver.start()
    try:
        return subprocess.run(["bash", "-c", command], cwd=repo, env=env).returncode
    finally:
        stop.set()
        save()


VOLUMES = {STORE: store, "/hf": hf_cache}
SECRETS = [modal.Secret.from_name("huggingface")]


@app.function(image=image, gpu="L40S", timeout=24 * 3600, volumes=VOLUMES, secrets=SECRETS)
def gpu_job(command: str, hours: float) -> int:
    return run_job(command, hours)


@app.function(image=image, timeout=24 * 3600, volumes=VOLUMES, secrets=SECRETS)
def cpu_job(command: str, hours: float) -> int:
    return run_job(command, hours)


@app.local_entrypoint()
def main(jobs: str):
    specs = json.loads(Path(jobs).read_text())
    calls = [(spec["name"], (cpu_job if spec.get("gpu", "L40S") is None else gpu_job)
              .spawn(spec["command"], min(float(spec.get("hours", 6)), 23.5))) for spec in specs]
    print(f"[modal] spawned {len(calls)} jobs: " + ", ".join(name for name, _ in calls), flush=True)
    failed = []
    for name, call in calls:
        try:
            code = call.get()
        except Exception as error:
            code = f"error: {error}"
        print(f"[modal] {name}: exit {code}", flush=True)
        if code != 0:
            failed.append(name)
    print(f"[modal] done; {len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""), flush=True)


@app.local_entrypoint()
def shell(command: str, gpu: bool = True):
    print(f"[modal] exit {(gpu_job if gpu else cpu_job).remote(command, 1.0)}")
