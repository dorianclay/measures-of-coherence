#!/bin/bash
# 002's measurement schedule, one recorded run per checkpoint and protocol, in experiment 002.
#
#   bash cloud/measure_002.sh <training-run-id>   # its eval checkpoints after step 0: in-task measures at each, and
#                                                  # the general measures at the final one
#   bash cloud/measure_002.sh base                # step 0, shared by every run: the base model, all measures
#
# In-task: event-belief-elicit-stated@1 (worded as training words it, no chance told), event-chance-probe-ridge@1,
# event-chance-revealed@1. General: belief-elicit-logprob@1, belief-elicit-stated@1, and the two probe protocols on one
# activations-last-token@1 extraction. A failed measurement is recorded as a failed run; the rest go on, and the script
# fails at the end. EXPERIMENT (default 002) records the runs elsewhere, for a trial of the schedule.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TARGET="${1:?usage: measure_002.sh <training-run-id> | base}"

FAILED=0
measure() {  # note, then the command
    local note="$1"; shift
    uv run record --experiment "${EXPERIMENT:-002}" --note "$note" -- "$@" || FAILED=1
}
in_task() {
    local ref="$1"
    measure "event-belief-elicit-stated@1 --told-as scenario on $ref" \
        python -m coherence.measure_towns --model "$ref" --protocol event-belief-elicit-stated@1 --told-as scenario
    for protocol in event-chance-probe-ridge@1 event-chance-revealed@1; do
        measure "$protocol on $ref" python -m probing.event_chance --model "$ref" --protocol "$protocol"
    done
}
general() {
    local ref="$1"
    for protocol in belief-elicit-logprob@1 belief-elicit-stated@1; do
        measure "$protocol on $ref" python -m coherence.measure_families --model "$ref" --protocol "$protocol"
    done
    local extraction
    extraction=$(uv run python -c "from coherence.record import new_run_id; print(new_run_id())")
    if uv run record --experiment "${EXPERIMENT:-002}" --run-id "$extraction" --note "activations of $ref" -- \
            python -m probing.extract --model "$ref"; then
        for protocol in belief-probe-linear@1 belief-probe-mlp@1; do
            measure "$protocol on $ref" python -m probing.probe --activations "$extraction" --protocol "$protocol"
        done
    else
        FAILED=1
    fi
}

if [ "$TARGET" = base ]; then
    in_task "$BASE"
    general "$BASE"
else
    read -r FINAL STEPS < <(uv run python -c "
from coherence import runs
run = runs.read(runs.find('$TARGET'))
steps = sorted(a['step'] for a in run.get('artifacts', []) if a.get('checkpoint') == 'eval' and a['step'] > 0)
print(run['planned_steps'], *steps)")
    for STEP in $STEPS; do
        in_task "$TARGET@step$STEP"
    done
    general "$TARGET@step$FINAL"
fi
exit $FAILED
