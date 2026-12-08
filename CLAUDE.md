# measures-of-coherence

Thesis research: does an LLM's coherence track its decisions? We train models with RL on decision games and measure the coherence of their beliefs and values (probing and elicitation) at checkpoints along the way. `ROADMAP.org` has the stages and what's current. Domain terms are in `CONTEXT.md`; use them.

## Experiments and runs

Every result belongs to an experiment and traces back to its runs. How experiments, runs, protocols, artifacts and segments are recorded is in `docs/design/experiment-recording.org`. Read it before creating an experiment, launching a run, or writing analysis. Its build order says which parts of the recorder exist yet.

The rules that hold everywhere:

- A registered experiment's hypothesis and analysis plan stay as committed. Any change is a dated deviation entry.
- Every run keeps its record, failed or not. Analysis reports every seed that ran.
- Figures and tables come from analysis scripts that take run ids; findings cite those figures.

## What needs the author's sign-off

Claude may freely: create DRAFT and exploratory experiments; write code and tests; launch runs estimated at up to 48 GPU-hours in total, and re-run failed segments of approved runs; write run notes; regenerate run tables, figures and `experiments/index.org`; draft analysis; push commits that contain only run records.

Ask the author first to: move an experiment to REGISTERED; add a deviation; write or change an experiment's **Findings**; bump a protocol version; delete any artifact or run record; launch a run estimated above 48 GPU-hours in total (state the estimate); push anything else.

### Standing grant, from 2026-12-08: answering H1 and H2 on Modal

The author asked Claude to work independently until 002's H1 and H2 have an answer. Until that is done, and in place of the rules above where they differ:

- **Compute:** up to 140 L40S GPU-hours on Modal in total (the $280 credit), across all experiments. Keep a running tally in `experiments/modal-budget.org`; stop and report to the author at 80% (112 GPU-hours).
- **Registration:** Claude may register 002 (or a successor main experiment) itself, once its plan is complete, and add dated deviations to it. Every deviation is reported to the author.
- **Pushing:** Claude may push experiment code and run records to `exp/NNN-*` branches and open PRs. Merging to `main` stays with the author.
- **Protocols:** Claude may add new protocols; changing or bumping an existing one still needs the author.
- **Findings:** Claude drafts them in each experiment's write-up; the author approves them before they go into a **Findings** section.

## Code

- One uv project; packages live in `src/` (`coherence`, `probing`, `analysis`). Run code as modules, e.g. `uv run python -m coherence.dutch_book`. Paths resolve from the repo root through `src/coherence/paths.py`, so the working directory doesn't matter.
- Large outputs go under `$COHERENCE_STORE` (local default: the gitignored `store/`), with only small outputs in git.
- Cluster jobs are sbatch files in `slurm/`, submitted from the repo root. The cluster caps each job at 48 GPU-hours, so a training run longer than that goes through `uv run submit-chain` as segments, and its training loop must resume from `coherence.runs.resume_state()` and stop on `coherence.runs.out_of_time()`.
- `src/probing/legacy/` is upstream's unported CCS pipeline; build new probe methods against the activations in `src/probing/`.

## Commits

One commit per finished unit of work. Experiment code goes on `exp/NNN-<slug>` and merges to `main` when stable; run-record commits go on the branch the code ran from.
