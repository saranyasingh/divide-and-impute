#!/bin/bash
# Sweep sampler settings (number of diffusion steps, groups, deterministic
# sampling, ...) on the trained CSDI-size models: scripts/sweep_sampler.py on
# the cluster. No training.
#
# Submit from the repository root:
#
#   DATASET=electricity MODEL=pristi sbatch scripts/cluster/sweep_sampler.sbatch
#
#   DATASET  electricity_mixed | electricity | traffic | beijing_air | aqi36 |
#            physionet
#   MODEL    csdi | pristi | sssd
#   PRESET   steps (default): one-shot and span-grouped at shares of the chain
#            deterministic: the same with the deterministic (DDIM) sampler
#            variants: number of groups, partial grouping, cheap re-pairing
#            Several presets, separated by spaces, run one after the other in
#            the same task: PRESET="steps deterministic"
#   DRAWS    draws per window (default 4, as in the paper's tables)
#
# All 18 pairs of model and data set are submitted, checked and tabulated by
#   bash scripts/cluster/submit_sampler_sweep.sh
#
# The job is an array of three tasks, one per seed, each on one GPU. Each task
# loads results/fully_trained/<run folder>/seed<k>.pt and writes
#   outputs/sampler_sweep/<run folder>/seed<k>.json
# A finished setting is skipped on resubmission. Tabulate with
#   uv run python scripts/report_sampler_sweep.py
#
# Setup is that of scripts/cluster/csdi_size_sample.sbatch. A short test:
#   DATASET=electricity MODEL=pristi sbatch --array=0 \
#       scripts/cluster/sweep_sampler.sbatch --smoke

#SBATCH --job-name=sweep-sampler
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

DATASET="${DATASET:?set DATASET (see the top of this file)}"
MODEL="${MODEL:?set MODEL to csdi, pristi or sssd}"
PRESET="${PRESET:-steps}"
SEED="${SLURM_ARRAY_TASK_ID:?submit with sbatch: the array index is the seed}"
RUN="${RUN:-uv run --no-sync python}"

export UV_OFFLINE=1
mkdir -p logs

for preset in $PRESET; do
    $RUN scripts/sweep_sampler.py --dataset "$DATASET" --model "$MODEL" \
        --preset "$preset" --seeds "$SEED" --device cuda \
        ${DRAWS:+--draws "$DRAWS"} "$@"
done
