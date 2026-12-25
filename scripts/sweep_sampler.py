"""Sample the trained CSDI-size models with many sampler settings, and score each.

No training. For every seed the trained model of ``--dataset`` and ``--model``
is loaded once and sampled with every setting of ``--preset``; the scores are
written after each setting, so a rerun continues where it stopped:

    uv run python scripts/sweep_sampler.py --dataset electricity --model pristi

A setting is ``key=value`` pairs joined by commas, e.g. ``k=1,s=17`` (one-shot,
17 steps) or ``k=3,s=17,eta=0`` (3 groups, 17 steps, no noise between steps):

- ``k``: number of groups; 1 is one-shot sampling.
- ``mode``: ``spans`` (default) or ``runs``, ``steps``, ``cells``.
- ``s``: reverse steps, evenly spaced among the trained ones (default: all).
- ``eta``: noise added between steps. 1 (default) is the DDPM sampler of the
  suite; 0 is the deterministic sampler of DDIM.
- ``var=1``: DDPM with the larger variance ``beta_t`` in place of the posterior
  variance.
- ``n``: draws per window (default 4).
- ``hi=f`` / ``lo=f``: group only at the noisiest / the least noisy fraction
  ``f`` of the steps, and run the other steps once for all cells.
- ``a``: how much of the other groups' current estimate is shown (0: none, as
  in grouped sampling).
- ``ref=r``: also draw a one-shot reference with ``r`` steps and re-pair the
  grouped draws to its rank order.

``--preset`` (steps as a share of the trained chain ``T``; 50 or 200):

- ``steps``: one-shot at T/10, T/5, T/3, T/2 and T, grouped at T/10, T/5, T/3
  and T.
- ``deterministic``: the same steps with ``eta=0``.
- ``variants``: 2 and 5 groups at equal compute, partial signal, grouping at
  the noisy half only, the larger variance, and run grouping re-paired to a
  cheap one-shot reference.

``--settings "k=1,s=8 k=3,s=8"`` runs the listed settings in place of a preset.
``--draws 32`` gives every setting that does not set ``n`` that many draws
(``n=32`` is added to its name, so runs at different draws are kept apart).

Every setting is scored with: the normalised CRPS of the tables; the mean
absolute error ``A`` and the mean pair distance ``S`` of the draws, which give
the expected ensemble CRPS at any number of draws ``n`` as
``A - (n - 1) / (2 n) * S`` (``A - S / 2`` is the fair score, free of the
ensemble size); the error of the median; the spread; and the rank histogram of
the truth among the draws. ``scripts/report_sampler_sweep.py`` tabulates them.

Results go to ``<out-dir>/sampler_sweep/<run folder>/seed<k>.json``. Options
that change no result: ``--seeds``, ``--device``, ``--data-dir``,
``--out-dir``, ``--checkpoints``. ``--smoke`` is a short test (4 windows).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))
import run_csdi_size as size  # noqa: E402
import run_csdi_size_sample as resample  # noqa: E402
import run_grouped_suite as suite  # noqa: E402
import run_imputation as lab_module  # noqa: E402

from divide_and_impute.grouped_sampling import group_labels  # noqa: E402
from divide_and_impute.joint_scores import (  # noqa: E402
    joint_scores,
    paper_scores,
    rank_repair,
)

DEFAULTS = {
    "k": 1,
    "mode": "spans",
    "s": None,
    "eta": 1.0,
    "var": 0.0,
    "n": 4,
    "hi": None,
    "lo": None,
    "a": 0.0,
    "ref": None,
}
SHARES = {"tenth": 0.1, "fifth": 0.2, "third": 1 / 3, "half": 0.5, "all": 1.0}


def preset_settings(preset: str, chain: int) -> list[str]:
    """The settings of a preset for a model trained with ``chain`` steps."""
    step = {name: max(2, -int(-chain * share // 1)) for name, share in SHARES.items()}
    one = [step[name] for name in ("tenth", "fifth", "third", "half", "all")]
    grouped = [step[name] for name in ("tenth", "fifth", "third", "all")]
    if preset == "steps":
        return [f"k=1,s={s}" for s in one] + [f"k=3,s={s}" for s in grouped]
    if preset == "deterministic":
        return [f"k=1,s={s},eta=0" for s in one] + [f"k=3,s={s},eta=0" for s in grouped]
    third, half, fifth, tenth = (
        step["third"],
        step["half"],
        step["fifth"],
        step["tenth"],
    )
    return [
        f"k=2,s={half}",
        f"k=5,s={fifth}",
        f"k=3,s={third},a=0.5",
        f"k=3,s={half},hi=0.5",
        f"k=1,s={third},var=1",
        f"k=3,s={third},var=1",
        f"k=3,mode=runs,s={third},ref={tenth}",
    ]


def parse_setting(setting: str) -> dict:
    out = dict(DEFAULTS)
    for part in setting.split(","):
        key, value = part.split("=")
        if key not in out:
            raise SystemExit(f"unknown key {key!r} in setting {setting!r}")
        out[key] = value if key == "mode" else float(value)
    for key in ("k", "n"):
        out[key] = int(out[key])
    for key in ("s", "ref"):
        out[key] = None if out[key] is None else int(out[key])
    return out


@torch.no_grad()
def sample(
    model,
    alpha_bar_full,
    observed,
    hidden,
    labels,
    *,
    steps,
    draws,
    seed,
    eta=1.0,
    large=False,
    grouped_at=None,
    strength=0.0,
    batch=256,
):
    """Draws of the hidden cells, ``(windows, draws, time, channels)``, and the
    model calls of one draw.

    ``labels`` gives the group of every cell (None: one-shot). While a group is
    denoised the other hidden cells hold noise at the step's level, as in
    training. ``grouped_at(i, count)`` says whether kept step ``i`` (0 is the
    least noisy) of ``count`` is run once per group; the other steps are run
    once for all cells.
    """
    device = next(model.parameters()).device
    full = len(alpha_bar_full)
    keep = np.unique(np.linspace(0, full - 1, steps or full).round().astype(int))
    bar = alpha_bar_full[keep].double().cpu()
    previous = torch.cat((bar.new_ones(1), bar[:-1]))
    count = len(keep)
    generator = torch.Generator().manual_seed(seed)

    def noise(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)

    windows = len(observed)
    out = np.empty((windows * draws, *observed.shape[1:]))
    calls = []
    for start in range(0, len(out), batch):
        index = np.arange(start, min(start + batch, len(out))) // draws
        cond = torch.as_tensor(observed[index], dtype=torch.float32, device=device)
        mask = torch.as_tensor(hidden[index], device=device)
        group = None
        present = []
        if labels is not None:
            group = torch.as_tensor(labels[index], device=device)
            present = torch.unique(group[mask]).tolist()
        x = torch.where(mask, noise(cond.shape), cond)
        clean = torch.zeros_like(x)  # the latest estimate of the clean values
        made = 0
        for i in range(count - 1, -1, -1):
            t = torch.full((len(index),), int(keep[i]), dtype=torch.long, device=device)
            per_group = len(present) > 1 and (
                grouped_at is None or grouped_at(i, count)
            )
            if per_group:
                eps = torch.zeros_like(x)
                scale = float((1 - bar[i]).sqrt())
                for g in present:
                    active = mask & (group == g)
                    fill = scale * noise(x.shape)
                    if strength:
                        fill = fill + strength * float(bar[i].sqrt()) * clean
                    shown = torch.where(mask & ~active, fill, x)
                    pred = model(shown, t, observed=cond, mask=mask, dt=1.0)
                    eps = torch.where(active, pred, eps)
                    made += 1
            else:
                eps = model(x, t, observed=cond, mask=mask, dt=1.0)
                made += 1
            a, p = float(bar[i]), float(previous[i])
            clean = (x - (1 - a) ** 0.5 * eps) / a**0.5
            if i == 0:
                new = clean
            elif large:
                beta = 1 - a / p
                new = (x - beta / (1 - a) ** 0.5 * eps) / (a / p) ** 0.5
                new = new + beta**0.5 * noise(x.shape)
            else:
                sigma = eta * ((1 - p) / (1 - a) * (1 - a / p)) ** 0.5
                new = (
                    p**0.5 * clean
                    + max(1 - p - sigma**2, 0.0) ** 0.5 * eps
                    + sigma * noise(x.shape)
                )
            x = torch.where(mask, new, cond)
        out[start : start + len(index)] = x.double().cpu().numpy()
        calls.append(made)
    out = out.reshape(windows, draws, *observed.shape[1:])
    return np.where(hidden[:, None], out, observed[:, None]), float(np.mean(calls))


def diagnostics(draws, truth, cells, scale, shift) -> dict:
    """Scores, spread and calibration of the draws on the scored cells."""
    n = draws.shape[1]
    error = np.abs(draws - truth[:, None]).mean(axis=1)
    order = 2 * np.arange(1, n + 1) - n - 1
    pair = 2 * np.sum(np.sort(draws, axis=1) * order[None, :, None, None], axis=1)
    pair = pair / (n * (n - 1))  # mean |x_i - x_j| over i != j
    total = cells.sum()
    mean, median = draws.mean(axis=1), np.median(draws, axis=1)
    rank = (draws < truth[:, None]).sum(axis=1)[cells]
    # The same two terms for the sum of the scored cells of a window.
    sums = np.where(cells[:, None], draws, 0).sum(axis=(2, 3))
    target = np.where(cells, truth, 0).sum(axis=(1, 2))
    sum_pair = 2 * np.sum(np.sort(sums, axis=1) * order[None], axis=1) / (n * (n - 1))
    paper = paper_scores(draws, truth, cells, scale=scale, shift=shift)
    abs_w = np.where(cells, error, 0).sum(axis=(1, 2))
    pair_w = np.where(cells, pair, 0).sum(axis=(1, 2))
    return {
        "draws": n,
        "n_cells": int(total),
        "crps": float(paper["crps"]),
        "crps_sum": float(paper["crps_sum"]),
        "crps_window_sum": float(paper["crps_window_sum"]),
        "abs_error": float(abs_w.sum() / total),
        "pair_distance": float(pair_w.sum() / total),
        "mae_median": float(np.abs(median - truth)[cells].mean()),
        "rmse_mean": float(np.sqrt(((mean - truth) ** 2)[cells].mean())),
        "bias": float((mean - truth)[cells].mean()),
        "spread": float(draws.std(axis=1, ddof=1)[cells].mean()),
        "rank_histogram": (np.bincount(rank, minlength=n + 1) / rank.size).tolist(),
        "window_abs_error": abs_w.tolist(),
        "window_pair_distance": pair_w.tolist(),
        "window_sum_abs_error": np.abs(sums - target[:, None]).mean(axis=1).tolist(),
        "window_sum_pair_distance": sum_pair.tolist(),
    }


def agreement(draws, truth, cells, labels) -> dict:
    """Share of same-side pairs, of the draws and of the truth, on the pairs
    whose two cells lie in different groups."""
    totals = joint_scores(draws, truth, cells, labels)["totals"]
    out = {}
    for kind in ("cross", "same_time_cross"):
        pairs = float(np.sum(totals[f"pairs_{kind}"]))
        if pairs:
            out[kind] = {
                "pairs": pairs,
                "draws": float(np.sum(totals[f"same_side_predicted_{kind}"]) / pairs),
                "truth": float(np.sum(totals[f"same_side_realised_{kind}"]) / pairs),
            }
    return out


def run_setting(setting, model, alpha_bar, lab, split, seed, max_windows) -> dict:
    p = parse_setting(setting)
    availability, truth = lab.avail[split], lab.z[split]
    if max_windows and len(availability) > max_windows:
        availability, truth = availability[:max_windows], truth[:max_windows]
    cells = lab.cells(split, len(availability))
    observed, hidden = np.where(availability, truth, 0.0), ~availability
    length, channels = hidden.shape[1:]
    labels = None
    if p["k"] > 1:
        rng = np.random.default_rng(seed + 99)
        labels = group_labels(hidden, p["k"], rng, mode=p["mode"])
    grouped_at = None
    if p["hi"] is not None:
        grouped_at = lambda i, count, f=p["hi"]: i >= (1 - f) * count  # noqa: E731
    if p["lo"] is not None:
        grouped_at = lambda i, count, f=p["lo"]: i < f * count  # noqa: E731
    # Attention over the channels grows with their square.
    per_pass = int(lab_module.PASS_LIMIT // (length * channels**2))
    batch = max(p["n"], per_pass // p["n"] * p["n"])
    common = dict(draws=p["n"], batch=batch)
    draws, calls = sample(
        model,
        alpha_bar,
        observed,
        hidden,
        labels,
        steps=p["s"],
        seed=1000 * seed + 7,
        eta=p["eta"],
        large=bool(p["var"]),
        grouped_at=grouped_at,
        strength=p["a"],
        **common,
    )
    scale = dict(scale=lab.scale, shift=lab.shift)
    result = diagnostics(draws, truth, cells, **scale)
    result["calls"] = calls
    if p["ref"] is not None:
        if labels is None:
            raise SystemExit("ref re-pairs grouped draws: give k > 1")
        reference, extra = sample(
            model,
            alpha_bar,
            observed,
            hidden,
            None,
            steps=p["ref"],
            seed=1000 * seed + 11,
            **common,
        )
        repaired = rank_repair(draws, reference)
        result["pairs"] = agreement(draws, truth, cells, labels)
        result["repaired"] = diagnostics(repaired, truth, cells, **scale)
        result["repaired"]["pairs"] = agreement(repaired, truth, cells, labels)
        result["reference"] = diagnostics(reference, truth, cells, **scale)
        result["reference"]["pairs"] = agreement(reference, truth, cells, labels)
        result["calls"] = calls + extra
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(suite.DATASETS))
    parser.add_argument("--model", required=True, choices=size.MODELS)
    parser.add_argument(
        "--preset", default="steps", choices=("steps", "deterministic", "variants")
    )
    parser.add_argument("--settings", default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs")
    parser.add_argument(
        "--checkpoints", type=Path, default=REPO / "results" / "fully_trained"
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    name = size.folder(args.dataset, args.model)
    source = args.checkpoints / name
    data = suite.prepare(args.dataset, args.data_dir)
    arguments = resample.trained_arguments(
        source, args.dataset, args.model, args.device
    )
    chain = int(arguments[arguments.index("--diffusion-steps") + 1])
    settings = (
        args.settings.split() if args.settings else preset_settings(args.preset, chain)
    )
    if args.draws is not None and args.draws != DEFAULTS["n"]:
        if args.draws < 2:
            raise SystemExit("--draws takes 2 or more")
        settings = [
            s if parse_setting(s)["n"] != DEFAULTS["n"] else f"{s},n={args.draws}"
            for s in settings
        ]
    out = args.out_dir / "sampler_sweep" / (name + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    for seed in (int(seed) for seed in args.seeds.split(",")):
        path = out / f"seed{seed}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        todo = [setting for setting in settings if setting not in done]
        if not todo:
            print(f"seed {seed}: already done", flush=True)
            continue
        lab_args = lab_module.parse_arguments(
            ["--data", str(data), *arguments, "--seed", str(seed)]
        )
        torch.manual_seed(seed)
        lab = lab_module.Lab(lab_args)
        model = lab_module.build_model(lab_args).to(args.device)
        model.load_state_dict(
            torch.load(source / f"seed{seed}.pt", map_location=args.device)
        )
        model.eval()
        config = lab_module.TrainingConfig(
            diffusion_steps=lab_args.diffusion_steps,
            beta_start=lab_args.beta_start,
            beta_end=lab_args.beta_end,
            schedule=lab_args.schedule,
        )
        alpha_bar = (1 - config.betas(dtype=torch.float64, device="cpu")).cumprod(0)
        split = "all" if lab_args.whole_series else "test"
        for setting in todo:
            began = time.time()
            result = run_setting(
                setting, model, alpha_bar, lab, split, seed, 4 if args.smoke else 0
            )
            result["seconds"] = time.time() - began
            with (out / f"seed{seed}.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)  # two jobs may share a seed
                done = json.loads(path.read_text()) if path.exists() else {}
                done[setting] = result
                path.write_text(json.dumps(done))
            fair = result["abs_error"] - result["pair_distance"] / 2
            print(
                f"seed {seed} {setting}: CRPS {result['crps']:.4f}, fair {fair:.4f}, "
                f"{result['calls']:.0f} calls, {result['seconds']:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
