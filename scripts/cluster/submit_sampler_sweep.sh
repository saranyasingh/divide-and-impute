#!/bin/bash
# The sampler sweep on the trained models, for all 18 pairs of model and data
# set: one-shot and span-grouped sampling at several numbers of diffusion
# steps, with the sampler of the paper (presets "steps") and with the
# deterministic one (DDIM, preset "deterministic"). No training.
#
# Run on a login node, from the repository root, in this order:
#
#   bash scripts/cluster/submit_sampler_sweep.sh check    # models and data
#   bash scripts/cluster/submit_sampler_sweep.sh smoke    # one short job
#   bash scripts/cluster/submit_sampler_sweep.sh all      # 18 jobs of 3 seeds
#   bash scripts/cluster/submit_sampler_sweep.sh status   # what has finished
#   bash scripts/cluster/submit_sampler_sweep.sh report   # the tables
#
# "all" can be given again at any time: a finished setting is skipped, so only
# what failed or timed out is run again.
#
# Settings, as environment variables:
#   DRAWS     draws per window (default 32). 4 gives the draws of the paper's
#             tables; the fair CRPS of the report does not depend on it, but is
#             noisier at few draws.
#   PRESET    default "steps deterministic"; add "variants" for the others
#   MODELS    default "csdi pristi sssd"
#   DATASETS  default "electricity_mixed electricity traffic beijing_air aqi36
#             physionet"
#   SEEDS     the job array, default 0-2
#   DRY_RUN=1 print the sbatch commands of "smoke" and "all", submit nothing
#
# Each task is one seed of one pair on one GPU (scripts/cluster/
# sweep_sampler.sbatch) and writes
#   outputs/sampler_sweep/<run folder>/seed<k>.json
# At 32 draws the whole sweep is about 25 GPU hours, and the longest task
# (CSDI on PhysioNet) a few hours.

set -euo pipefail
cd "$(dirname "$0")/../.."

DRAWS="${DRAWS:-32}"
PRESET="${PRESET:-steps deterministic}"
MODELS="${MODELS:-csdi pristi sssd}"
DATASETS="${DATASETS:-electricity_mixed electricity traffic beijing_air aqi36 physionet}"
SEEDS="${SEEDS:-0-2}"
RUN="${RUN:-uv run --no-sync python}"
JOB=scripts/cluster/sweep_sampler.sbatch

folder() { # data set, model
    if [ "$2" = csdi ]; then echo "$1_csdi_size"; else echo "$1_$2_csdi_size"; fi
}

submit() { # data set, model, further sbatch arguments
    local dataset=$1 model=$2
    shift 2
    if [ -n "${DRY_RUN:-}" ]; then
        echo "DATASET=$dataset MODEL=$model PRESET=\"$PRESET\" DRAWS=$DRAWS sbatch $*"
    else
        DATASET=$dataset MODEL=$model PRESET=$PRESET DRAWS=$DRAWS RUN=$RUN sbatch "$@"
    fi
}

check() {
    local missing=0 dataset model seed
    for dataset in $DATASETS; do
        for model in $MODELS; do
            for seed in 0 1 2; do
                file="results/fully_trained/$(folder "$dataset" "$model")/seed$seed.pt"
                if [ ! -f "$file" ]; then
                    echo "missing trained model: $file"
                    missing=1
                fi
            done
        done
    done
    # The compute nodes have no internet: fetch the data here.
    for dataset in $DATASETS; do
        $RUN scripts/run_csdi_size.py --dataset "$dataset" --model csdi --prepare-only
    done
    if [ "$missing" = 1 ]; then
        echo "check failed: trained models are missing (git pull, or git lfs pull)"
        exit 1
    fi
    echo "check passed: models and data are in place"
}

case "${1:-}" in
check)
    check
    ;;
smoke)
    mkdir -p logs
    DRAWS=4 submit electricity pristi --array=0 --time=00:30:00 "$JOB" --smoke
    echo "when it has finished: tail logs/sweep-sampler-*_0.out"
    ;;
all)
    mkdir -p logs
    for model in $MODELS; do
        for dataset in $DATASETS; do
            submit "$dataset" "$model" --array="$SEEDS" "$JOB"
        done
    done
    ;;
status)
    $RUN - "$DRAWS" "$PRESET" "$MODELS" "$DATASETS" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from sweep_sampler import preset_settings

draws, presets, models, datasets = sys.argv[1:]
suffix = "" if draws == "4" else f",n={draws}"
unfinished = 0
for model in models.split():
    chain = 200 if model == "sssd" else 50
    wanted = [s + suffix for p in presets.split() for s in preset_settings(p, chain)]
    for dataset in datasets.split():
        name = dataset + ("" if model == "csdi" else f"_{model}") + "_csdi_size"
        cells = []
        for seed in range(3):
            path = Path("outputs/sampler_sweep") / name / f"seed{seed}.json"
            done = json.loads(path.read_text()) if path.exists() else {}
            have = sum(s in done for s in wanted)
            unfinished += have < len(wanted)
            cells.append(f"{have}/{len(wanted)}")
        print(f"{name:36s} seeds 0,1,2: {'  '.join(cells)}")
print("all finished" if not unfinished else f"{unfinished} seed files unfinished")
PY
    ;;
report)
    $RUN scripts/report_sampler_sweep.py
    ;;
*)
    sed -n '2,35p' "$0"
    exit 1
    ;;
esac
