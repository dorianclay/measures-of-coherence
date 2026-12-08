#!/bin/bash
# Bring the run records Modal jobs saved (/store/_records on the coherence-store Volume) into this repo, then
# regenerate the run tables and the index. Records already here are overwritten by the saved copy, which is newer.
#   bash cloud/pull_records.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
uv run modal volume get coherence-store _records "$TMP" --force >/dev/null
if [ -d "$TMP/_records/experiments" ]; then
    rsync -a "$TMP/_records/experiments/" experiments/
fi
uv run experiments index
git status --short experiments/
