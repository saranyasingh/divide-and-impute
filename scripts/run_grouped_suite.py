"""One-shot against grouped sampling: the fixed suite, one data set and one model.

    uv run python scripts/run_grouped_suite.py --dataset traffic --model csdi

Choose the data set and the model; everything else is fixed in this file, so
that runs by different people are the same experiment. For each of the three
seeds the script trains one model on even mix over the five mask arms, fills
the hidden cells of the test windows by one-shot sampling (the baseline) and
by grouped sampling from that same model, re-pairs the grouped draws by the
ranks of the one-shot draws, and scores all three on the same cells. It then
writes ``summary.md`` and ``summary.json``. Instructions:
``docs/grouped_suite.md``.

The work is done by ``scripts/run_imputation.py``; this file only fixes
its arguments. It runs on CPU with four threads, on a laptop, under Slurm
(``scripts/cluster/grouped_suite.sbatch``) and on Modal
(``scripts/modal_grouped_suite.py``) alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LAB = REPO / "scripts" / "run_imputation.py"
SEEDS = (0, 1, 2)
THREADS = 4

# The same for every data set and model.
COMMON = (
    "--policy even_mix --menu family --fill noise "  # baseline training: even mix
    "--batch-size 16 --lr 0.001 --hidden 32 --layers 2 --heads 4 "
    "--n-samples 4 --groups 3 --group-mode runs --joint --no-proxy "
    f"--mask-seed 0 --threads {THREADS}"
).split()

# The noise schedule each model was built for, and its training length.
MODELS = {
    "csdi": (
        "--arch csdi --diffusion-steps 50 --beta-start 0.0001 --beta-end 0.5 "
        "--schedule quadratic --steps 2000"
    ).split(),
    "pristi": (
        "--arch pristi --diffusion-steps 50 --beta-start 0.0001 --beta-end 0.2 "
        "--schedule quadratic --steps 2000"
    ).split(),
    "sssd": (
        "--arch sssd --diffusion-steps 200 --beta-start 0.0001 --beta-end 0.02 "
        "--schedule linear --steps 10000"
    ).split(),
}

# The gap mask of the earlier experiments: 13 steps hidden in every channel
# after 12 observed, plus irregular and channel-specific gaps.
GAP_MASK = (
    "--block-length 13 --observe-length 12 --gap-rate 0.1 --channel-specific 0.35"
)

# file: the data file under --data-dir. prepare: the script that writes it.
# lab: data, mask, windows and split. scored: "test" (the last 15% of time, or
# the test months) or "all" (every window; the model sees none of the scored
# cells in either case).
DATASETS = {
    "electricity_mixed": {
        "what": "LSTNet electricity, 8 clients; gap mask; scored on the last 15%",
        "file": "electricity.npz",
        "prepare": ["prepare_electricity.py"],
        "lab": f"--n-channels 8 {GAP_MASK} --window 73 --period 24 "
        "--stride 24 --eval-stride 72",
        "scored": "test",
    },
    "electricity": {
        "what": "CSDI-paper electricity (GluonTS), 8 series; gap mask; whole series",
        "file": "gluonts_electricity.npz",
        "prepare": ["prepare_gluonts.py", "--dataset", "electricity"],
        "lab": f"--n-channels 8 {GAP_MASK} --window 73 --period 24 "
        "--stride 1 --eval-stride 48 --whole-series",
        "scored": "all",
    },
    "traffic": {
        "what": "CSDI-paper traffic (GluonTS), 8 series; gap mask; whole series",
        "file": "gluonts_traffic.npz",
        "prepare": ["prepare_gluonts.py", "--dataset", "traffic"],
        "lab": f"--n-channels 8 {GAP_MASK} --window 73 --period 24 "
        "--stride 1 --eval-stride 48 --whole-series",
        "scored": "all",
    },
    "physionet": {
        "what": "CSDI's healthcare test: PhysioNet 2012, 35 variables, 48 hours "
        "per patient; 50% of the readings of the test patients hidden at random",
        "file": "physionet.npz",
        "prepare": ["prepare_physionet.py"],
        "lab": "--n-channels 35 --missing-rate 0.5 --train-on-recorded "
        "--score-normalised --window 48 --period 48 --stride 48 --eval-stride 48",
        "scored": "test",
    },
    "aqi36": {
        "what": "CSDI's air-quality test: AQI-36, 36 stations; the test cells and "
        "test months (3, 6, 9, 12) of CSDI; 36-hour windows",
        "file": "aqi36.npz",
        "prepare": ["prepare_aqi36.py"],
        "lab": "--n-channels 36 --file-test-cells --train-on-recorded "
        "--test-months 3,6,9,12 --window 36 --period 36 --stride 1 --eval-stride 36",
        "scored": "test",
    },
    "beijing_air": {
        "what": "UCI Beijing multi-site PM2.5, 12 stations, real gaps; gap mask "
        "on top; scored on hidden readings in the last 15%",
        "file": "beijing_air.npz",
        "prepare": ["prepare_beijing_air.py"],
        "lab": f"--n-channels 12 {GAP_MASK} --window 73 --period 24 "
        "--stride 24 --eval-stride 72",
        "scored": "test",
    },
}

# The block-missing mask of GRIN and PriSTI: each sensor loses stretches of 1
# to 4 hours, plus 5% of single readings. On five-minute data that is 12 to 48
# steps (PriSTI's METR-LA and PEMS-BAY setting); on hourly data 1 to 4 steps.
# The mask covers the whole series and the hidden readings of the last 15% of
# time are scored, as for the gap mask. Windows of 24 steps, as PriSTI uses.
BLOCK_5MIN = (
    "--block-missing --fault-rate 0.0015 --point-rate 0.05 "
    "--fault-min 12 --fault-max 48 --window 24 --period 24 "
    "--stride 6 --eval-stride 24"
)
DATASETS.update(
    {
        "metr_la_block": {
            "what": "METR-LA, 207 traffic sensors, 5 minutes; block-missing mask "
            "of PriSTI on top of the real gaps; scored on the last 15%",
            "file": "metr_la_5min.npz",
            "prepare": ["prepare_metr_la.py", "--resample-minutes", "5"],
            "lab": f"--n-channels 207 {BLOCK_5MIN}",
            "scored": "test",
        },
        "pems_bay_block": {
            "what": "PEMS-BAY, 325 traffic sensors, 5 minutes; block-missing mask "
            "of PriSTI; scored on the last 15%",
            "file": "pems_bay_5min.npz",
            "prepare": ["prepare_pems_bay.py"],
            "lab": f"--n-channels 325 {BLOCK_5MIN}",
            "scored": "test",
        },
        "intel_lab_block": {
            "what": "Intel Berkeley Lab, 20 temperature sensors, 5 minutes; "
            "block-missing mask on top of the real outages; scored on the last 15%",
            "file": "intel_lab_5min.npz",
            "prepare": ["prepare_intel_lab.py", "--bin-minutes", "5"],
            "lab": f"--n-channels 20 {BLOCK_5MIN}",
            "scored": "test",
        },
        "aqi36_block": {
            "what": "AQI-36, 36 stations, hourly; block-missing mask (1 to 4 "
            "hours, plus 5%) on top of the real gaps; CSDI's test months",
            "file": "aqi36.npz",
            "prepare": ["prepare_aqi36.py"],
            "lab": "--n-channels 36 --block-missing --fault-rate 0.0015 "
            "--point-rate 0.05 --fault-min 1 --fault-max 4 "
            "--test-months 3,6,9,12 --window 36 --period 36 --stride 1 "
            "--eval-stride 36",
            "scored": "test",
        },
    }
)

# The data sets of the regime test (scripts/report_regime_test.py), none of
# them used when the claim it tests was made. Three with the gap mask, which
# hides all channels together: one with a strong daily cycle (solar), one that
# is close to a random walk (exchange), and one in between (taxi). Two with
# the same gaps shifted in time channel by channel (--stagger), so that some
# channel is observed at almost every time step. The lab settings are those of
# `electricity` and `traffic`, the other two GluonTS files.
GLUONTS_LAB = (
    f"--n-channels 8 {GAP_MASK} --window 73 --period 24 "
    "--stride 1 --eval-stride 48 --whole-series"
)
DATASETS.update(
    {
        "solar": {
            "what": "GluonTS solar, 8 stations, hourly; gap mask; whole series",
            "file": "gluonts_solar.npz",
            "prepare": ["prepare_gluonts.py", "--dataset", "solar"],
            "lab": GLUONTS_LAB,
            "scored": "all",
        },
        "taxi": {
            "what": "GluonTS taxi, 8 locations, half-hourly; gap mask; whole series",
            "file": "gluonts_taxi.npz",
            "prepare": ["prepare_gluonts.py", "--dataset", "taxi"],
            # One month of data: score every window of 24 steps, not every other.
            "lab": GLUONTS_LAB.replace("--eval-stride 48", "--eval-stride 24"),
            "scored": "all",
        },
        "exchange": {
            "what": "LSTNet exchange rates, 8 currencies, daily; gap mask; "
            "whole series",
            "file": "exchange.npz",
            "prepare": ["prepare_exchange.py"],
            "lab": GLUONTS_LAB,
            "scored": "all",
        },
        "solar_staggered": {
            "what": "GluonTS solar, 8 stations, hourly; the gap mask shifted in "
            "time channel by channel; whole series",
            "file": "gluonts_solar.npz",
            "prepare": ["prepare_gluonts.py", "--dataset", "solar"],
            "lab": f"{GLUONTS_LAB} --stagger",
            "scored": "all",
        },
        "electricity_staggered": {
            "what": "CSDI-paper electricity (GluonTS), 8 series; the gap mask "
            "shifted in time channel by channel; whole series",
            "file": "gluonts_electricity.npz",
            "prepare": ["prepare_gluonts.py", "--dataset", "electricity"],
            "lab": f"{GLUONTS_LAB} --stagger",
            "scored": "all",
        },
    }
)

SAMPLERS = (("one_shot", "One-shot"), ("grouped", "Grouped"), ("repaired", "Re-paired"))
METRICS = (
    ("crps", "CRPS"),
    ("mae", "MAE"),
    ("mse", "MSE"),
    ("rmse", "RMSE"),
    ("crps_sum", "CRPS-sum"),
)
# The paired totals behind each metric's change (divide_and_impute.joint_scores).
CHANGE_OF = {
    "crps": "crps",
    "mae": "abs_error",
    "mse": "squared_error",
    "rmse": "rmse",
    "crps_sum": "crps_sum",
}


# --smoke: a few minutes to see that a setup runs. Its numbers mean nothing.
SMOKE = "--steps 20 --eval-max-windows 4".split()


def lab_arguments(
    dataset: str, model: str, data_dir: Path, smoke: bool = False
) -> list[str]:
    spec = DATASETS[dataset]
    return [
        "--data",
        str(data_dir / spec["file"]),
        *spec["lab"].split(),
        *MODELS[model],
        *COMMON,
        *(SMOKE if smoke else ()),
    ]


def settings_id(dataset: str, model: str, smoke: bool = False) -> str:
    """A short hash of every fixed argument of this data set and model."""
    text = " ".join(lab_arguments(dataset, model, Path("data"), smoke))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def git_commit() -> str:
    given = os.environ.get("DENSIFFUSION_GIT_COMMIT")
    if given:
        return given
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def prepare(dataset: str, data_dir: Path) -> Path:
    spec = DATASETS[dataset]
    path = data_dir / spec["file"]
    if path.exists():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    script, *extra = spec["prepare"]
    command = [sys.executable, str(REPO / "scripts" / script), *extra]
    command += ["--output", str(path)]
    print("preparing", path, flush=True)
    subprocess.run(command, check=True, cwd=REPO, env=environment())
    return path


def environment() -> dict:
    source = str(REPO / "src")
    path = os.environ.get("PYTHONPATH")
    return {
        **os.environ,
        "PYTHONPATH": source if not path else f"{source}{os.pathsep}{path}",
        "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
    }


def run_seed(
    dataset: str, model: str, seed: int, data_dir: Path, out: Path, smoke: bool
) -> Path:
    result = out / f"seed{seed}.json"
    identity = {"settings": settings_id(dataset, model, smoke), "commit": git_commit()}
    stamp = out / f"seed{seed}.run.json"
    if result.exists() and stamp.exists():
        if json.loads(stamp.read_text())["settings"] == identity["settings"]:
            print(f"seed {seed}: already done, {result}", flush=True)
            return result
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(LAB),
        *lab_arguments(dataset, model, data_dir, smoke),
        "--seed",
        str(seed),
        "--save-model",
        str(out / f"seed{seed}.pt"),
        "--save-draws",
        str(out / f"seed{seed}_draws.npz"),
        "--out",
        str(result),
    ]
    print(f"seed {seed}:", " ".join(command), flush=True)
    with open(out / f"seed{seed}.log", "w") as log:
        subprocess.run(
            command, check=True, cwd=REPO, env=environment(), stdout=log, stderr=log
        )
    stamp.write_text(json.dumps({**identity, "command": command[2:]}, indent=1))
    return result


def ratio(count, excess) -> tuple[float, float]:
    """A ratio of two sums over windows, in points, with its standard error."""
    count, excess = np.asarray(count, float), np.asarray(excess, float)
    used = count > 0
    if not used.any():
        return float("nan"), float("nan")
    gap = excess.sum() / count.sum()
    residual = (excess - gap * count)[used]
    n = int(used.sum())
    error = np.sqrt(n / (n - 1) * np.sum(residual**2)) / count.sum() if n > 1 else 0.0
    return 100 * float(gap), 100 * float(error)


def coherence(joint: dict, kind: str) -> dict:
    """The coherence numbers of one kind of pair. See docs/grouped_suite.md.

    For two hidden cells at one time step: how often both lie on the same side
    of their own median draws. ``draws`` is that share over the draws,
    ``truth`` the share for the true values, and ``gap`` is truth minus draws
    in points: zero when the draws move together as the truth does, positive
    when they are too independent.
    """
    out = {"pairs": int(joint["one_shot"][f"pairs_{kind}"])}
    count = joint["one_shot"]["totals"][f"pairs_{kind}"]
    excess = {}
    for sampler, _ in SAMPLERS:
        scores = joint[sampler]
        totals = scores["totals"]
        excess[sampler] = np.asarray(
            totals[f"same_side_realised_{kind}"], float
        ) - np.asarray(totals[f"same_side_predicted_{kind}"], float)
        gap, error = ratio(count, excess[sampler])
        out[sampler] = {
            "draws": 100 * scores[f"same_side_predicted_{kind}"],
            "truth": 100 * scores[f"same_side_realised_{kind}"],
            "gap": gap,
            "gap_se": error,
        }
    for sampler in ("grouped", "repaired"):
        gap, error = ratio(count, excess[sampler] - excess["one_shot"])
        out[f"{sampler}_minus_one_shot"] = {"gap": gap, "gap_se": error}
    return out


def read_seed(path: Path, scored: str) -> dict:
    result = json.loads(path.read_text())
    joint = result[f"{scored}_joint"]
    out = {
        "windows": joint["one_shot"]["n_windows"],
        "cells": joint["one_shot"]["n_cells"],
        "draws": joint["one_shot"]["n_draws"],
        "parameters": result["parameters"],
        "arms": result["arms"],
        "arm_probs": result["arm_probs"],
        "train_seconds": result["train_seconds"],
        "eval_seconds": result["eval_seconds"],
        "scores": {s: {m: joint[s][m] for m, _ in METRICS} for s, _ in SAMPLERS},
        "changes": {},
        "coherence": {
            "same_time": coherence(joint, "same_time"),
            "same_time_two_groups": coherence(joint, "same_time_cross"),
        },
    }
    for name in ("grouped_vs_one_shot", "repaired_vs_one_shot"):
        changes = joint["changes"][name]
        out["changes"][name] = {
            metric: {
                "percent": 100 * changes[total]["change"],
                "se": 100 * changes[total]["standard_error"],
            }
            for metric, total in CHANGE_OF.items()
            if total in changes
        }
    return out


def number(value: float) -> str:
    return f"{value:.4g}"


def change(entry: dict | None) -> str:
    if entry is None:
        return "n/a"
    return f"{entry['percent']:+.1f}% ± {entry['se']:.1f}"


def summarise(dataset: str, model: str, out: Path, smoke: bool = False) -> None:
    summarise_folder(
        out,
        title=f"{dataset}, {model}" + (" (SMOKE TEST, not a result)" if smoke else ""),
        what=DATASETS[dataset]["what"],
        scored=DATASETS[dataset]["scored"],
        identity={
            "dataset": dataset,
            "model": model,
            "smoke": smoke,
            "settings": settings_id(dataset, model, smoke),
            "arguments": lab_arguments(dataset, model, Path("data"), smoke),
        },
    )


def summarise_folder(
    out: Path, *, title: str, what: str, scored: str, identity: dict | None = None
) -> None:
    """Write ``summary.md`` and ``summary.json`` from the ``seed<k>.json`` of ``out``.

    ``identity`` is the suite's own record of a run (with its settings id). A
    run outside the suite, such as scripts/modal_aqi36_csdi_size.py, gives none.
    """
    seeds = {}
    for seed in SEEDS:
        path = out / f"seed{seed}.json"
        if path.exists():
            seeds[seed] = read_seed(path, scored)
    if not seeds:
        print("no finished seed to summarise")
        return
    summary = {
        **(identity or {"title": title}),
        "seeds": {str(seed): value for seed, value in seeds.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    settings = (
        f"Settings id `{identity['settings']}`. "
        if identity
        else "Not a suite run: its settings are in `run.json`. "
    )
    lines = [
        f"# {title}",
        "",
        f"{what}.",
        "",
        f"{settings}Seeds finished: "
        f"{', '.join(map(str, seeds))} of {', '.join(map(str, SEEDS))}. "
        "All three samplers use one model per seed (even mix over "
        f"{len(next(iter(seeds.values()))['arms'])} arms) and are scored on the "
        "same cells. Lower is better. ± is the standard error over windows.",
        "",
        "## Scores",
        "",
        "| Seed | Sampler | " + " | ".join(label for _, label in METRICS) + " |",
        "| ---: | --- | " + " | ".join("---:" for _ in METRICS) + " |",
    ]
    for seed, value in seeds.items():
        for sampler, label in SAMPLERS:
            cells = [number(value["scores"][sampler][m]) for m, _ in METRICS]
            lines.append(f"| {seed} | {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Change against one-shot (the even-mix baseline)",
        "",
        "| Seed | Sampler | " + " | ".join(label for _, label in METRICS) + " |",
        "| ---: | --- | " + " | ".join("---:" for _ in METRICS) + " |",
    ]
    for seed, value in seeds.items():
        for name, label in (
            ("grouped_vs_one_shot", "Grouped"),
            ("repaired_vs_one_shot", "Re-paired"),
        ):
            cells = [change(value["changes"][name].get(m)) for m, _ in METRICS]
            lines.append(f"| {seed} | {label} | " + " | ".join(cells) + " |")
    for key, title in (
        ("same_time", "Coherence: every pair of hidden cells at one time step"),
        (
            "same_time_two_groups",
            "Coherence: the pairs that grouped sampling draws in two groups",
        ),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "Share of pairs on the same side of their medians, for the draws "
            "and for the truth. Gap = truth minus draws, in points; larger "
            "means the draws move together less than the truth does.",
            "",
            "| Seed | Pairs | Sampler | Draws | Truth | Gap | Gap minus one-shot's |",
            "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for seed, value in seeds.items():
            block = value["coherence"][key]
            for sampler, label in SAMPLERS:
                row = block[sampler]
                against = block.get(f"{sampler}_minus_one_shot")
                extra = (
                    "n/a"
                    if against is None
                    else f"{against['gap']:+.1f} ± {against['gap_se']:.1f}"
                )
                lines.append(
                    f"| {seed} | {block['pairs']:,} | {label} | "
                    f"{row['draws']:.1f}% | {row['truth']:.1f}% | "
                    f"{row['gap']:+.1f} ± {row['gap_se']:.1f} | {extra} |"
                )
    first = next(iter(seeds.values()))
    lines += [
        "",
        f"Scored: {first['windows']} windows, {first['cells']:,} cells, "
        f"{first['draws']} draws per window. Model: {first['parameters']:,} "
        "parameters.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out / 'summary.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    # The rest changes where files go or how the work is split, never a result.
    parser.add_argument(
        "--seeds",
        default=",".join(map(str, SEEDS)),
        help="which of the seeds 0,1,2 this call runs (to split them over jobs)",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/grouped_suite")
    parser.add_argument(
        "--prepare-only", action="store_true", help="write the data file and stop"
    )
    parser.add_argument(
        "--summary-only", action="store_true", help="rebuild summary.md and stop"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="a few minutes to see that the setup runs: 20 training steps, 4 "
        "windows, written under <output>/smoke. Not a result",
    )
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if not set(seeds) <= set(SEEDS):
        parser.error(f"--seeds takes a subset of {SEEDS}")
    root = args.output / "smoke" if args.smoke else args.output
    out = root / args.dataset / args.model
    if not args.summary_only:
        prepare(args.dataset, args.data_dir)
        if args.prepare_only:
            return
        for seed in seeds:
            run_seed(args.dataset, args.model, seed, args.data_dir, out, args.smoke)
    summarise(args.dataset, args.model, out, args.smoke)


if __name__ == "__main__":
    main()
