#!/bin/bash
# Copy small files of runs' store directories from the coherence-store Volume into the local $COHERENCE_STORE (default
# store/), for analysis scripts that read them. Large artifacts (checkpoints, activations) stay on the Volume.
#   bash cloud/pull_store.sh <run-id> ... [-- <file> ...]     # default files: dataset.jsonl rewards.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=() FILES=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do RUNS+=("$1"); shift; done
[ $# -gt 0 ] && shift
FILES=("$@")
[ ${#FILES[@]} -eq 0 ] && FILES=(dataset.jsonl rewards.jsonl)
STORE="${COHERENCE_STORE:-store}"
for RUN in "${RUNS[@]}"; do
    mkdir -p "$STORE/$RUN"
    for FILE in "${FILES[@]}"; do
        uv run modal volume get coherence-store "$RUN/$FILE" "$STORE/$RUN/$FILE" --force >/dev/null
    done
done
