#!/bin/bash
# The regime test: grouped against one-shot sampling on data sets that were
# not used to make the claim, against the sampler of the paper (DDPM) and
# against the deterministic one (DDIM). What is predicted and why: the top of
# scripts/report_regime_test.py.
#
# Two stages. "train" trains one model per seed (scripts/run_csdi_size.py, as
# for the paper's data sets). "sweep" samples those models with the settings
# of the test (scripts/sweep_sampler.py); it needs the trained models.
#
# Run on a login node, from the repository root, in this order:
#
#   bash scripts/cluster/submit_regime_test.sh check    # fetch the data
#   bash scripts/cluster/submit_regime_test.sh smoke    # one short training job
#   bash scripts/cluster/submit_regime_test.sh train    # 15 jobs of 3 seeds
#   bash scripts/cluster/submit_regime_test.sh sweep    # 15 jobs of 3 seeds
#   bash scripts/cluster/submit_regime_test.sh status   # what has finished
#   bash scripts/cluster/submit_regime_test.sh report   # predictions, verdicts
#
# "train" and "sweep" can be given again at any time: a finished seed or
# setting is skipped. "sweep" leaves out a pair whose models are not all
# trained and says so.
#
# Settings, as environment variables:
#   DATASETS  default "solar exchange solar_staggered electricity_staggered
#             taxi", in the order of what they add to the test
#   MODELS    default "csdi pristi sssd"
#   DRAWS     draws per window in the sweep (default 32, as the sampler sweep
#             on the paper's data sets)
#   SEEDS     the job array, default 0-2
#   DRY_RUN=1 print the sbatch commands, submit nothing
#
# Output: outputs/<run folder>/ (models, the run's own one-shot and grouped
# scores at 4 draws) and outputs/sampler_sweep/<run folder>/seed<k>.json.
# The names do not clash with the sampler sweep on the paper's data sets.

set -euo pipefail
cd "$(dirname "$0")/../.."

DATASETS="${DATASETS:-solar exchange solar_staggered electricity_staggered taxi}"
MODELS="${MODELS:-csdi pristi sssd}"
DRAWS="${DRAWS:-32}"
SEEDS="${SEEDS:-0-2}"
RUN="${RUN:-uv run --no-sync python}"

folder() { # data set, model
    if [ "$2" = csdi ]; then echo "$1_csdi_size"; else echo "$1_$2_csdi_size"; fi
}

submit() { # environment assignments, then the sbatch arguments
    if [ -n "${DRY_RUN:-}" ]; then
        echo "$*"
    else
        env RUN="$RUN" "$@"
    fi
}

trained() { # data set, model: are the three models there?
    local seed
    for seed in 0 1 2; do
        [ -f "outputs/$(folder "$1" "$2")/seed$seed.pt" ] || return 1
        [ -f "outputs/$(folder "$1" "$2")/seed$seed.json" ] || return 1
    done
}

case "${1:-}" in
check)
    # The compute nodes have no internet: fetch the data here.
    for dataset in $DATASETS; do
        $RUN scripts/run_csdi_size.py --dataset "$dataset" --model csdi --prepare-only
    done
    echo "check passed: the data files are in place"
    ;;
smoke)
    mkdir -p logs
    submit DATASET=solar_staggered MODEL=pristi sbatch --array=0 --time=00:30:00 \
        scripts/cluster/csdi_size.sbatch --smoke
    echo "when it has finished: tail logs/csdi-size-*_0.out"
    ;;
train)
    mkdir -p logs
    for dataset in $DATASETS; do
        for model in $MODELS; do
            if trained "$dataset" "$model"; then
                echo "trained already: $(folder "$dataset" "$model")"
                continue
            fi
            submit DATASET="$dataset" MODEL="$model" sbatch --array="$SEEDS" \
                --job-name=regime-train scripts/cluster/csdi_size.sbatch
        done
    done
    ;;
sweep)
    mkdir -p logs
    for dataset in $DATASETS; do
        for model in $MODELS; do
            if ! trained "$dataset" "$model"; then
                echo "not trained yet, left out: $(folder "$dataset" "$model")"
                continue
            fi
            settings=$($RUN scripts/report_regime_test.py --print-settings "$dataset" "$model")
            submit DATASET="$dataset" MODEL="$model" DRAWS="$DRAWS" sbatch \
                --array="$SEEDS" --job-name=regime-sweep \
                scripts/cluster/sweep_sampler.sbatch \
                --checkpoints outputs --settings "$settings"
        done
    done
    ;;
status)
    $RUN - "$DRAWS" "$MODELS" "$DATASETS" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from report_regime_test import settings
from run_csdi_size import folder

draws, models, datasets = sys.argv[1:]
suffix = "" if draws == "4" else f",n={draws}"
unfinished = 0
for dataset in datasets.split():
    for model in models.split():
        name = folder(dataset, model)
        wanted = [s + suffix for s in settings(dataset, model)]
        cells = []
        for seed in range(3):
            model_file = Path("outputs") / name / f"seed{seed}.json"
            path = Path("outputs/sampler_sweep") / name / f"seed{seed}.json"
            done = json.loads(path.read_text()) if path.exists() else {}
            have = sum(s in done for s in wanted)
            unfinished += have < len(wanted)
            state = "trained" if model_file.exists() else "untrained"
            cells.append(f"{state} {have}/{len(wanted)}")
        print(f"{name:44s} seeds 0,1,2: {'   '.join(cells)}")
print("all finished" if not unfinished else f"{unfinished} seed files unfinished")
PY
    ;;
report)
    $RUN scripts/report_regime_test.py --draws "$DRAWS"
    ;;
*)
    sed -n '2,36p' "$0"
    exit 1
    ;;
esac
