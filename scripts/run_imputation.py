"""Train a diffusion imputer on a sparse series and score how it fills the gaps.

The engine of the grouped-sampling suite. It hides cells of a series (or uses
the file's own test cells), trains one model with the even mix of training
masks, fills the hidden cells of the test windows by one-shot sampling and,
with ``--groups``, by grouped sampling from the same model, and scores both on
the same cells. The model never sees a scored cell, in training or as input.

    uv run python scripts/run_imputation.py --data data/electricity.npz \
        --fill noise --groups 3 --group-mode spans --joint \
        --out outputs/example/seed0.json

For results that go in a table, do not call this script yourself: use
``scripts/run_grouped_suite.py``, which fixes every argument.
See docs/grouped_suite.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from divide_and_impute.architectures.csdi import CSDIDenoiser
from divide_and_impute.architectures.pristi import PriSTIDenoiser, PriSTIEncoder
from divide_and_impute.architectures.sssd import SSSDDenoiser
from divide_and_impute.datasets import (
    fit_normalizer,
    linear_fill,
    load_multivariate_dataset,
)
from divide_and_impute.grouped_sampling import (
    GroupedDDPMSampler,
    group_labels,
    paired_score_change,
    window_score_totals,
)
from divide_and_impute.joint_scores import (
    compare_scores,
    rank_repair,
    score_draws,
    shuffle_groups,
)
from divide_and_impute.metrics import crps
from divide_and_impute.models import ImputationModel
from divide_and_impute.observation_masks import (
    artificial_observation_mask,
    positivity_audit,
    task_codes,
)
from divide_and_impute.samplers import DDPMSampler
from divide_and_impute.training import TrainingConfig
from divide_and_impute.training_masks import (
    DEFAULT_FAMILY_ARMS,
    MaskSampler,
    sample_with_arm,
)

ARCHITECTURES = ("csdi", "pristi", "sssd")


def windows(array: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    return np.stack([array[s : s + length] for s in starts])


def gap_lengths(observed: np.ndarray) -> np.ndarray:
    """Lengths of the natural missing runs, per channel, from the mask alone."""
    lengths = []
    for channel in observed.T:
        hidden = np.concatenate(([False], ~channel, [False]))
        edges = np.flatnonzero(hidden[1:] != hidden[:-1])
        lengths.extend((edges[1::2] - edges[::2]).tolist())
    return np.asarray(lengths or [1], dtype=np.int64)


def month_windows(test_steps: np.ndarray, length: int, stride: int, eval_stride: int):
    """Window starts for a split by calendar month (CSDI's air-quality test).

    Training windows lie wholly in the training months. Each run of test
    months is cut into windows that do not overlap; a last window ends with
    the run and scores only the steps no earlier window scored, so no cell is
    scored twice. Validation windows are training windows, further apart.
    """
    edges = np.flatnonzero(np.diff(np.r_[False, test_steps, False].astype(int)))
    test_runs = list(zip(edges[::2], edges[1::2], strict=True))
    inside = np.convolve(~test_steps, np.ones(length, dtype=int), "valid") == length
    train = np.flatnonzero(inside)[::stride]
    starts, scored = [], []
    for first, last in test_runs:
        for start in range(first, last - length + 1, length):
            starts.append(start)
            scored.append(np.ones(length, dtype=bool))
        left = (last - first) % length
        if left and last - first >= length:
            starts.append(last - length)
            scored.append(np.arange(length) >= length - left)
    test = np.asarray(starts, dtype=int)
    test_scored = np.asarray(scored, dtype=bool).reshape(len(test), length)
    val = train[:: max(eval_stride // max(stride, 1), 1)]
    whole = np.ones(length, dtype=bool)
    return (
        {"train": train, "val": val, "test": test, "all": test},
        {
            "train": np.broadcast_to(whole, (len(train), length)).copy(),
            "val": np.broadcast_to(whole, (len(val), length)).copy(),
            "test": test_scored,
            "all": test_scored,
        },
    )


def block_missing_mask(
    steps: int,
    channels: int,
    *,
    fault_rate: float,
    point_rate: float,
    fault_min: int,
    fault_max: int,
    seed: int,
) -> np.ndarray:
    """The cells hidden by the block-missing setting of GRIN and PriSTI.

    Follows ``sample_mask`` of the GRIN code (Cini et al., 2022), which PriSTI
    uses for METR-LA and PEMS-BAY with ``p=0.0015``, ``p_noise=0.05`` and
    stretches of 12 to 48 five-minute steps: each cell starts a fault with
    probability ``fault_rate``; every fault of a sensor lasts one length drawn
    for that sensor from ``fault_min`` up to, not including, ``fault_max``;
    single cells are hidden on top with probability ``point_rate``.
    """
    if not 1 <= fault_min <= fault_max:
        raise SystemExit("--fault-min must be at least 1 and at most --fault-max")
    rng = np.random.default_rng(seed + 173)
    hidden = rng.random((steps, channels)) < fault_rate
    for channel in range(channels):
        starts = np.flatnonzero(hidden[:, channel])
        if not len(starts):
            continue
        length = fault_min
        if fault_max > fault_min:
            length += int(rng.integers(fault_max - fault_min))
        cells = (starts[:, None] + np.arange(length)[None]).ravel()
        hidden[np.clip(cells, 0, steps - 1), channel] = True
    return hidden | (rng.random((steps, channels)) < point_rate)


def stagger(observed: np.ndarray, cycle: int) -> np.ndarray:
    """Shift each channel of a ``(steps, channels)`` mask by its own lag.

    The lags are spread evenly over one ``cycle`` of the block pattern (its
    observed and hidden steps together), and the shift wraps around the end of
    the series. Every channel keeps the gaps it had, at other times, so the
    hidden share and the gap lengths of a channel do not change; what changes
    is that the channels are no longer hidden at the same time steps.
    """
    channels = observed.shape[1]
    lags = np.round(np.arange(channels) * cycle / channels).astype(int)
    return np.stack([np.roll(observed[:, c], lags[c]) for c in range(channels)], axis=1)


class Lab:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        values, _, info = load_multivariate_dataset(Path(args.data))
        values = values[0, :, : args.n_channels]
        steps, channels = values.shape

        def side(name):
            array = info.get(name)
            return None if array is None else array[0, :, : args.n_channels]

        # Cells with a reading in the file. A file without gaps has all of them.
        recorded = side("observed")
        if recorded is None:
            recorded = np.ones(values.shape, dtype=bool)
        recorded = recorded & np.isfinite(values)
        length, day = args.window, args.period
        # The steps that train the model, and the steps that are scored.
        train_steps = np.arange(steps) < int(0.7 * steps)
        test_months = None
        if args.test_months:
            start = np.datetime64(info["start"], "h")
            month = (start + np.arange(steps)).astype("datetime64[M]")
            month = month.astype(int) % 12 + 1
            test_months = np.isin(month, [int(m) for m in args.test_months.split(",")])
            train_steps = ~test_months
        # known: cells whose true value the file holds. observed: cells the
        # model may see. The scored cells are known and not observed.
        known = recorded
        if args.file_test_cells:
            # The file's own test cells (AQI-36: the cells CSDI scores).
            held = side("eval_mask")
            if held is None:
                raise SystemExit("--file-test-cells: the file has no eval_mask")
            known = recorded | (held & np.isfinite(values))
            observed = recorded & ~held
        elif args.block_missing:
            observed = ~block_missing_mask(
                steps,
                channels,
                fault_rate=args.fault_rate,
                point_rate=args.point_rate,
                fault_min=args.fault_min,
                fault_max=args.fault_max,
                seed=args.mask_seed,
            )
            observed = observed & recorded
        elif args.missing_rate is None:
            observed = artificial_observation_mask(
                steps,
                channels,
                mode="mixed",
                block_length=args.block_length,
                observe_length=args.observe_length,
                gap_rate=args.gap_rate,
                channel_specific=args.channel_specific,
                seed=args.mask_seed,
            )
            observed = np.broadcast_to(observed, (1, steps, channels))[0]
            if args.stagger:
                observed = stagger(observed, args.observe_length + args.block_length)
            observed = observed & recorded
        else:
            # Single values removed at random: the test mask of the CSDI
            # paper for its healthcare data (its section 6.1).
            if not 0.0 < args.missing_rate < 1.0:
                raise SystemExit("--missing-rate must be between 0 and 1")
            removed = np.random.default_rng(args.mask_seed + 91).random(
                (steps, channels)
            )
            observed = removed >= args.missing_rate
            if info.get("observed") is None:
                observed[[0, -1]] = True
            observed = observed & recorded
        values = np.where(known, values, 0.0)
        if args.train_on_recorded:
            # As CSDI: test cells are hidden in the test part only, and the
            # training part keeps every reading.
            observed = np.where(train_steps[:, None], known, observed)
        normalizer = fit_normalizer(
            values[None, train_steps], observed=observed[None, train_steps]
        )
        self.truth = np.where(known, (values - normalizer.mean) / normalizer.std, 0.0)
        # Back to the units of the data, for the scores of --joint.
        self.scale = np.asarray(normalizer.std, dtype=np.float64)
        self.shift = np.asarray(normalizer.mean, dtype=np.float64)
        if args.score_normalised:
            self.scale, self.shift = np.ones(channels), np.zeros(channels)
        self.observed = observed
        # Score the middle of each evaluation window: context on both sides.
        centre = np.zeros(length, dtype=bool)
        centre[(length - day) // 2 : (length - day) // 2 + day] = True
        self.centre = centre
        if test_months is None:
            train_stop = int(0.7 * steps)
            val_start = -(-train_stop // day) * day
            test_start = -(-int(0.85 * steps) // day) * day
            self.starts = {
                "train": np.arange(0, train_stop - length + 1, args.stride),
                "val": np.arange(val_start, test_start - length + 1, args.eval_stride),
                "test": np.arange(test_start, steps - length + 1, args.eval_stride),
                # Every window of the series, for --whole-series.
                "all": np.arange(0, steps - length + 1, args.eval_stride),
            }
            self.scored = {
                k: np.broadcast_to(centre, (len(s), length)).copy()
                for k, s in self.starts.items()
            }
        else:
            self.starts, self.scored = month_windows(
                test_months, length, args.stride, args.eval_stride
            )
        self.avail = {k: windows(observed, s, length) for k, s in self.starts.items()}
        self.known = {k: windows(known, s, length) for k, s in self.starts.items()}
        self.z = {k: windows(self.truth, s, length) for k, s in self.starts.items()}
        # A window with fewer than two readings gives the model nothing to
        # condition on. No such window exists in a file without gaps.
        for name in ("train", "val", "test", "all"):
            keep = self.avail[name].sum(axis=(1, 2)) >= 2
            for store in (self.avail, self.z, self.known, self.scored, self.starts):
                store[name] = store[name][keep]
        self.lengths = gap_lengths(observed[train_steps])
        self.arms = list(DEFAULT_FAMILY_ARMS)
        self.masks = {
            k: MaskSampler(a, donors=self.avail["train"]) for k, a in self.avail.items()
        }
        self.audit = positivity_audit(observed, period=day)

    def cells(self, split: str, count: int | None = None) -> np.ndarray:
        """The scored cells of ``split``: hidden, with a known true value."""
        chosen = slice(None) if count is None else slice(count)
        return (
            ~self.avail[split][chosen]
            & self.known[split][chosen]
            & self.scored[split][chosen][:, :, None]
        )

    def sample_arm(self, split: str, arm: int, indices: np.ndarray, rng) -> np.ndarray:
        """The cells one training mask arm hides in windows ``indices``."""
        return sample_with_arm(
            self.masks[split], self.arms[arm], indices, rng, self.lengths
        )

    def arm_names(self) -> list[str]:
        return [arm.family for arm in self.arms]


def policy_probs(lab: Lab, policy: str) -> np.ndarray:
    """The share of training steps each mask arm gets.

    ``even_mix`` gives every arm the same share (the suite's training); the
    name of one arm trains on that arm alone.
    """
    names = lab.arm_names()
    if policy == "even_mix":
        return np.full(len(names), 1.0 / len(names))
    if policy in names:
        return np.eye(len(names))[names.index(policy)]
    raise SystemExit(f"unknown policy {policy!r}; give even_mix or one of {names}")


def build_model(args: argparse.Namespace) -> torch.nn.Module:
    """The denoiser of ``--arch``, sized by ``--hidden``, ``--layers``, ``--heads``.

    Every architecture takes the same call, so training and both samplers are
    the same code for all of them.
    """
    if args.arch == "pristi":
        return ImputationModel(
            PriSTIDenoiser(width=args.hidden, heads=args.heads, layers=args.layers),
            encoder=PriSTIEncoder(
                channels=args.n_channels, width=args.hidden, heads=args.heads
            ),
        )
    if args.arch == "sssd":
        return ImputationModel(
            SSSDDenoiser(
                args.n_channels,
                width=args.hidden,
                layers=args.layers,
                state_size=args.hidden,
            )
        )
    return CSDIDenoiser(
        args.n_channels,
        hidden_channels=args.hidden,
        residual_layers=args.layers,
        attention_heads=args.heads,
    )


def other_cells(fill: str, alpha, noise, conditioning_np, target_np, dtype):
    """Input for hidden cells that are not SSL targets (no value exists there)."""
    if fill == "zeros":
        return torch.zeros_like(noise)
    if fill == "noise":  # CSDI: a noised zero, the channel mean after scaling
        return (1 - alpha).sqrt() * noise
    line = np.zeros_like(target_np)
    time_axis = np.arange(target_np.shape[1])
    for i in range(len(target_np)):
        for channel in range(target_np.shape[2]):
            known = conditioning_np[i, :, channel]
            if known.any():  # a channel with nothing to condition on keeps the mean
                line[i, :, channel] = np.interp(
                    time_axis, time_axis[known], target_np[i, known, channel]
                )
    return (
        alpha.sqrt() * torch.as_tensor(line, dtype=dtype) + (1 - alpha).sqrt() * noise
    )


def denoising_error(
    model, alpha_bar, target, availability, targets, steps, noise, fill
):
    """Squared noise-prediction error at every cell, for SSL targets ``targets``."""
    alpha = alpha_bar[steps, None, None]
    conditioning = availability & ~targets
    observed = torch.where(conditioning, target, torch.zeros_like(target))
    noised = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
    other = other_cells(
        fill, alpha, noise, conditioning.numpy(), target.numpy(), target.dtype
    )
    noisy = torch.where(targets, noised, torch.where(conditioning, target, other))
    # The inputs are built on the CPU, from the same random numbers whatever
    # the device; the model runs where its parameters are.
    device = next(model.parameters()).device
    prediction = model(
        noisy.to(device),
        steps.to(device),
        observed=observed.to(device),
        mask=(~conditioning).to(device),
        dt=1.0,
    )
    return (prediction - noise.to(device)).square()


BEGAN = time.time()
# Largest grouped-sampling pass, in draws x steps x channels squared. The
# largest pass of the runs before this limit existed was 1.4e8 (physionet).
PASS_LIMIT = 2.0e8


def note(text: str) -> None:
    """A progress line on stderr, with the minutes since the start. No result."""
    print(
        f"[{(time.time() - BEGAN) / 60:7.1f} min] {text}", file=sys.stderr, flush=True
    )


def train(lab: Lab, model, config: TrainingConfig, probs, args) -> list[float]:
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    alpha_bar = (1 - config.betas(dtype=torch.float32, device="cpu")).cumprod(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, [int(0.75 * args.steps), int(0.9 * args.steps)], gamma=0.1
    )
    availability, values = lab.avail["train"], lab.z["train"]
    history, running = [], 0.0
    model.train()
    every, began = max(100, args.steps // 100 // 100 * 100), time.time()
    for step in range(args.steps):
        indices = rng.integers(0, len(availability), size=args.batch_size)
        avail = availability[indices]
        arms = rng.choice(len(probs), size=args.batch_size, p=probs)
        targets = np.zeros((args.batch_size, *availability.shape[1:]), dtype=bool)
        for arm in np.unique(arms):
            rows = np.flatnonzero(arms == arm)
            targets[rows] = lab.sample_arm("train", int(arm), indices[rows], rng)
        target = torch.as_tensor(
            np.where(avail, values[indices], 0.0), dtype=torch.float32
        )
        steps_t = torch.randint(len(alpha_bar), (args.batch_size,), generator=generator)
        noise = torch.randn(target.shape, generator=generator)
        mask = torch.as_tensor(targets)
        error = denoising_error(
            model,
            alpha_bar,
            target,
            torch.as_tensor(avail),
            mask,
            steps_t,
            noise,
            args.fill,
        )
        mask = mask.to(error.device)
        loss = error[mask].mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += loss.item()
        if (step + 1) % 100 == 0:
            history.append(running / 100)
            running = 0.0
        if (step + 1) % every == 0 or step == 9:
            pace = (time.time() - began) / (step + 1)
            note(
                f"training step {step + 1:,} of {args.steps:,}"
                + (f", loss {history[-1]:.4f}" if history else "")
                + f", {pace:.3f} s a step, "
                f"about {pace * (args.steps - step - 1) / 60:.0f} min left"
            )
    return history


@dataclass(frozen=True)
class RespacedConfig(TrainingConfig):
    """The schedule of a chain that visits only ``keep`` of ``full_steps`` steps.

    The betas are those of the shorter chain, so that its cumulative alphas are
    the full chain's at the kept steps (the respacing of Nichol and Dhariwal,
    2021). ``diffusion_steps`` is the number of kept steps.
    """

    full_steps: int = 0
    keep: tuple[int, ...] = ()

    def betas(self, *, dtype, device):
        full = TrainingConfig(
            diffusion_steps=self.full_steps,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            schedule=self.schedule,
        ).betas(dtype=torch.float64, device="cpu")
        alpha_bar = (1 - full).cumprod(0)[list(self.keep)]
        previous = torch.cat((alpha_bar.new_ones(1), alpha_bar[:-1]))
        return (1 - alpha_bar / previous).to(dtype=dtype, device=device)


class RespacedModel(torch.nn.Module):
    """Call the denoiser with the full chain's index of each kept step."""

    def __init__(self, model, keep):
        super().__init__()
        self.model = model
        device = next(model.parameters()).device
        self.register_buffer(
            "keep", torch.as_tensor(keep, device=device), persistent=False
        )

    def forward(self, noisy, steps, **kwargs):
        return self.model(noisy, self.keep[steps], **kwargs)


def respace(model, config, sample_steps: int):
    """The model and schedule for sampling with ``sample_steps`` evenly spaced steps."""
    if not 1 <= sample_steps <= config.diffusion_steps:
        raise ValueError("--sample-steps must be between 1 and --diffusion-steps")
    keep = np.unique(
        np.linspace(0, config.diffusion_steps - 1, sample_steps).round().astype(int)
    )
    short = RespacedConfig(
        diffusion_steps=len(keep),
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        schedule=config.schedule,
        batch_size=config.batch_size,
        unavailable_fill=config.unavailable_fill,
        full_steps=config.diffusion_steps,
        keep=tuple(int(k) for k in keep),
    )
    return RespacedModel(model, keep), short


def sample_missing(model, config, availability, truth, args, groups: int):
    """Draw the missing cells at once, or ``groups`` groups of them at a time.

    Returns the draws and, for grouped sampling, the group of every cell.
    """
    kwargs = dict(factor=1, n_samples=args.n_samples, dt=1.0, mask=~availability)
    observed = np.where(availability, truth, 0.0)
    rng = np.random.default_rng(
        args.seed + 99 if args.sample_seed is None else args.sample_seed
    )
    steps = args.sample_steps
    if groups > 1 and args.grouped_sample_steps is not None:
        # Fewer steps for grouped sampling only, to match one-shot's model calls.
        steps = args.grouped_sample_steps
    if steps is not None:
        model, config = respace(model, config, steps)
    if groups <= 1:
        return DDPMSampler(model, config).sample(observed, rng=rng, **kwargs), None
    # All windows in one pass, as every earlier run did, unless that would not
    # fit in memory: attention over the channels grows with their square.
    windows, length, channels = availability.shape
    fits = max(1, int(PASS_LIMIT // (args.n_samples * length * channels**2)))
    if windows > fits:
        note(f"grouped sampling in passes of {fits} windows")
    whole = replace(
        config,
        batch_size=min(windows, fits) * args.n_samples,
        unavailable_fill="zeros" if args.fill == "zeros" else "noise",
    )
    sampler = GroupedDDPMSampler(
        model,
        whole,
        groups=groups,
        mode=args.group_mode,
        group_below=args.group_below,
    )
    draws = sampler.sample(observed, rng=rng, **kwargs)
    return draws, sampler.last_labels


def window_crps(draws: np.ndarray, truth: np.ndarray, cells: np.ndarray) -> list:
    """Per-window CRPS totals over ``cells`` (the formula of ``metrics.crps``)."""
    return window_score_totals(draws, truth, cells).tolist()


def paired_change(first: dict, second: dict) -> dict:
    """Relative CRPS change of ``second`` against ``first`` on the same cells."""
    return paired_score_change(first["window_crps"], second["window_crps"])


def impute_scores(
    lab: Lab, model, config, split: str, args, groups: int = 1, keep: dict | None = None
) -> dict:
    """Sample the missing cells of ``split`` and score them against the dense truth.

    ``keep``, if given, receives the draws, the group labels, the truth and the
    scored cells, for ``joint_report``.
    """
    availability, truth = lab.avail[split], lab.z[split]
    if args.eval_max_windows and len(availability) > args.eval_max_windows:
        availability, truth = (
            availability[: args.eval_max_windows],
            truth[: args.eval_max_windows],
        )
    draws, labels = sample_missing(model, config, availability, truth, args, groups)
    cells = lab.cells(split, len(availability))
    if keep is not None:
        keep.update(
            draws=draws,
            labels=labels,
            truth=truth,
            cells=cells,
            availability=availability,
        )
    # A channel without a reading in a window is drawn at the channel mean
    # (zero after scaling) by the linear baseline.
    anchored = availability.copy()
    anchored[:, 0] |= ~availability.any(axis=1)
    line = linear_fill(np.where(availability, truth, 0.0), ~anchored)
    median = np.median(draws, axis=1)
    learnable = windows(
        lab.audit["learnable"], lab.starts[split][: len(availability)], args.window
    )
    # The ensemble CRPS of n draws has expectation
    # abs_error - (n - 1) / (2 n) * pair_distance, so the two terms give the
    # score any other number of draws would have.
    count = draws.shape[1]
    order = 2 * np.arange(1, count + 1) - count - 1
    pairs = np.sum(np.sort(draws, axis=1) * order[None, :, None, None], axis=1)
    scores = {
        "n_cells": int(cells.sum()),
        "crps": float(crps(draws, truth, mask=cells)),
        "mae": float(np.abs(median - truth)[cells].mean()),
        "rmse_mean": float(np.sqrt(((draws.mean(axis=1) - truth) ** 2)[cells].mean())),
        "linear_mae": float(np.abs(line - truth)[cells].mean()),
        "spread": float(draws.std(axis=1)[cells].mean()),
        "abs_error": float(np.abs(draws - truth[:, None]).mean(axis=1)[cells].mean()),
        "pair_distance": float(2 * pairs[cells].mean() / max(count * (count - 1), 1)),
        "window_crps": window_crps(draws, truth, cells),
    }
    for name, part in (
        ("learnable", cells & learnable),
        ("unlearnable", cells & ~learnable),
    ):
        if part.any():
            scores[f"{name}_n_cells"] = int(part.sum())
            scores[f"{name}_crps"] = float(crps(draws, truth, mask=part))
            scores[f"{name}_mae"] = float(np.abs(median - truth)[part].mean())
            scores[f"{name}_linear_mae"] = float(np.abs(line - truth)[part].mean())
    codes = task_codes(availability)
    scores["by_geometry"] = {
        str(int(code)): [
            int((cells & (codes == code)).sum()),
            float(np.abs(median - truth)[cells & (codes == code)].mean()),
        ]
        for code in np.unique(codes[cells])
    }
    return scores


def save_draws(path: Path, lab: Lab, one_shot: dict, grouped: dict) -> None:
    """Write the draws of both samplers, so that they can be scored again.

    The file holds the draws at the missing cells of every window (normalised
    values, zero elsewhere), the group of every cell, the scored cells, and
    the dense truth at the missing cells. The truth is there for scoring.
    """
    missing = ~one_shot["availability"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        one_shot=np.where(missing[:, None], one_shot["draws"], 0).astype(np.float32),
        grouped=np.where(missing[:, None], grouped["draws"], 0).astype(np.float32),
        labels=np.asarray(grouped["labels"]).astype(np.int8),
        truth=np.where(missing, one_shot["truth"], 0).astype(np.float32),
        cells=one_shot["cells"],
        availability=one_shot["availability"],
        scale=np.asarray(lab.scale, dtype=np.float64),
        shift=np.asarray(lab.shift, dtype=np.float64),
    )
    tmp.replace(path)


def joint_report(lab: Lab, one_shot: dict, grouped: dict, args) -> dict:
    """The CSDI paper's metrics and the joint checks, for both samplers.

    Both are scored on the same cells: the missing cells in the middle of each
    window, against the dense truth. The paper's metrics are in the units of
    the data, the joint checks in normalised values. A pair of cells is "cross"
    when grouped sampling drew the two in different groups. Each sampler is
    also scored after ``shuffle_groups``, which keeps every cell's draws and
    every group whole and removes the link between groups: for one-shot draws
    the change says what that link is worth, for grouped draws it must be zero
    up to chance, because the groups are independent already.
    """
    cells, truth = one_shot["cells"], one_shot["truth"]
    labels = grouped["labels"]
    rng = np.random.default_rng(args.seed + 4242)
    hidden = ~one_shot["availability"]
    # Random cells in place of the gaps: every pair of cells of a gap becomes cross.
    scattered = group_labels(hidden, args.groups, rng, mode="cells")

    def score(draws, groups=labels):
        return score_draws(
            draws, truth, cells, groups, scale=lab.scale, shift=lab.shift
        )

    scored = {
        "one_shot": score(one_shot["draws"]),
        "grouped": score(grouped["draws"]),
        "one_shot_shuffled": score(shuffle_groups(one_shot["draws"], labels, rng)),
        "grouped_shuffled": score(shuffle_groups(grouped["draws"], labels, rng)),
        "one_shot_scattered": score(
            shuffle_groups(one_shot["draws"], scattered, rng), scattered
        ),
        # The grouped values in the order of the one-shot draws.
        "repaired": score(rank_repair(grouped["draws"], one_shot["draws"])),
    }
    scored["changes"] = {
        "grouped_vs_one_shot": compare_scores(scored["one_shot"], scored["grouped"]),
        "shuffled_vs_one_shot": compare_scores(
            scored["one_shot"], scored["one_shot_shuffled"]
        ),
        "shuffled_vs_grouped": compare_scores(
            scored["grouped"], scored["grouped_shuffled"]
        ),
        "repaired_vs_one_shot": compare_scores(scored["one_shot"], scored["repaired"]),
        "repaired_vs_grouped": compare_scores(scored["grouped"], scored["repaired"]),
        "scattered_vs_one_shot": compare_scores(
            score(one_shot["draws"], scattered), scored["one_shot_scattered"]
        ),
    }
    scored["groups_of_scored_cells"] = np.bincount(
        labels[cells], minlength=args.groups
    ).tolist()
    return scored


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The lab arguments, from ``argv`` or the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-channels", type=int, default=8)
    parser.add_argument("--observe-length", type=int, default=12)
    parser.add_argument("--block-length", type=int, default=13)
    parser.add_argument("--gap-rate", type=float, default=0.1)
    parser.add_argument("--channel-specific", type=float, default=0.35)
    parser.add_argument(
        "--stagger",
        action="store_true",
        help="shift the block pattern in time by a different amount in every "
        "channel, so that the channels are not hidden together: each channel "
        "keeps its own gaps, and at most time steps some channel is observed",
    )
    parser.add_argument(
        "--missing-rate",
        type=float,
        default=None,
        help=(
            "remove single values at random with this probability, in place of "
            "the block pattern (the test mask of CSDI's healthcare experiment)"
        ),
    )
    parser.add_argument(
        "--block-missing",
        action="store_true",
        help="the block-missing mask of GRIN and PriSTI in place of the block "
        "pattern: each sensor loses stretches of --fault-min to --fault-max "
        "steps, started with probability --fault-rate at each step, plus "
        "single values with probability --point-rate",
    )
    parser.add_argument("--fault-rate", type=float, default=0.0015)
    parser.add_argument("--point-rate", type=float, default=0.05)
    parser.add_argument("--fault-min", type=int, default=12)
    parser.add_argument("--fault-max", type=int, default=48)
    parser.add_argument(
        "--file-test-cells",
        action="store_true",
        help="hide and score the test cells the data file names (eval_mask; "
        "for AQI-36 the cells CSDI scores) in place of an artificial mask",
    )
    parser.add_argument(
        "--train-on-recorded",
        action="store_true",
        help="hide the test cells in the scored part only; the training part "
        "keeps every reading (as CSDI trains)",
    )
    parser.add_argument(
        "--test-months",
        default=None,
        help="comma-separated calendar months that are scored; the other "
        "months train (CSDI's air-quality test: 3,6,9,12)",
    )
    parser.add_argument(
        "--score-normalised",
        action="store_true",
        help="with --joint: the paper's metrics on normalised values (as CSDI "
        "scores its healthcare data) and not in the units of the data",
    )
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--window", type=int, default=73)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--eval-stride", type=int, default=72)
    parser.add_argument("--eval-max-windows", type=int, default=0)
    parser.add_argument(
        "--policy",
        default="even_mix",
        help="training masks: even_mix (every arm the same share) or one arm's name",
    )
    parser.add_argument(
        "--menu",
        choices=("family",),
        default="family",
        help="the set of training mask arms; there is one, the five-arm family",
    )
    parser.add_argument(
        "--fill",
        choices=("zeros", "noise", "linear"),
        default="zeros",
        help="what the model is shown at hidden cells it is not predicting",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="train for this many passes over the training windows, rounded "
        "down to a thousand steps, in place of --steps",
    )
    parser.add_argument(
        "--min-steps", type=int, default=0, help="with --epochs: never fewer steps"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--arch",
        choices=ARCHITECTURES,
        default="csdi",
        help="denoiser: CSDI (default), PriSTI or SSSD",
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=50,
        help="diffusion steps; the defaults of this and the next three are CSDI's",
    )
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.5)
    parser.add_argument(
        "--schedule", choices=("linear", "quadratic"), default="quadratic"
    )
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cpu",
        help="where the model trains and samples (cpu or cuda)",
    )
    parser.add_argument(
        "--sample-steps",
        type=int,
        default=None,
        help="sample with this many evenly spaced diffusion steps (default: all)",
    )
    parser.add_argument(
        "--grouped-sample-steps",
        type=int,
        default=None,
        help="diffusion steps of grouped sampling only (default: as one-shot); "
        "a third of one-shot's steps makes 3 groups cost the same model calls",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="seed of the sampling noise at evaluation (default: seed + 99)",
    )
    parser.add_argument(
        "--whole-series",
        action="store_true",
        help="score the hidden cells of every window of the series instead of "
        "the test split",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="does nothing; accepted because the suite's recorded commands give it",
    )
    parser.add_argument(
        "--group-mode", choices=("cells", "runs", "spans", "steps"), default="cells"
    )
    parser.add_argument("--save-model", type=Path, default=None)
    parser.add_argument("--load-model", type=Path, default=None)
    parser.add_argument(
        "--groups",
        type=int,
        default=0,
        help="also score sampling the missing cells in this many groups",
    )
    parser.add_argument(
        "--group-below",
        type=int,
        default=None,
        help="group only at diffusion steps below this index (default: all steps)",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="with --groups: also score both samplers with the metrics of the "
        "CSDI paper (CRPS, CRPS-sum, MAE, RMSE, MSE) and with joint checks",
    )
    parser.add_argument(
        "--save-draws",
        type=Path,
        default=None,
        help="with --joint: write the draws of both samplers to this .npz",
    )
    args = parser.parse_args(argv)
    if args.joint and args.groups <= 1:
        parser.error("--joint compares the two samplers: give --groups")
    if args.save_draws is not None and not args.joint:
        parser.error("--save-draws needs --joint")
    return args


def main() -> None:
    args = parse_arguments()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    lab = Lab(args)
    if args.epochs is not None:
        passes = args.epochs * len(lab.avail["train"]) // args.batch_size
        args.steps = max(passes // 1000 * 1000, args.min_steps, 1000)
        print(f"{args.epochs} epochs: {args.steps} training steps", flush=True)
    note(
        f"data ready: {lab.observed.shape[0]:,} steps, "
        f"{lab.observed.shape[1]} channels, "
        f"{len(lab.avail['train']):,} training windows, device {args.device}"
    )
    audit = {k: v for k, v in lab.audit.items() if k != "learnable"}
    probs = policy_probs(lab, args.policy)
    note(f"masks ready; training for {args.steps:,} steps")
    results = {
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "arms": lab.arm_names(),
        "arm_probs": np.asarray(probs).tolist(),
        "audit": audit,
        "windows": {k: int(len(v)) for k, v in lab.avail.items()},
    }

    config = TrainingConfig(
        diffusion_steps=args.diffusion_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        schedule=args.schedule,
        batch_size=256,
    )
    model = build_model(args).to(args.device)
    results["parameters"] = sum(p.numel() for p in model.parameters())
    started = time.time()
    if args.load_model is not None:
        model.load_state_dict(torch.load(args.load_model, map_location=args.device))
        results["train_loss"] = [float("nan")]
    else:
        results["train_loss"] = train(lab, model, config, probs, args)
    if args.save_model is not None:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save_model)
    results["train_seconds"] = time.time() - started
    started = time.time()
    split = "all" if args.whole_series else "test"
    kept_one, kept_grouped = ({}, {}) if args.joint else (None, None)
    note(
        f"sampling one-shot: {len(lab.avail[split]):,} windows, {args.n_samples} draws"
    )
    results[split] = impute_scores(lab, model, config, split, args, keep=kept_one)
    if args.groups > 1:
        note(f"sampling grouped ({args.groups} groups)")
        results[f"{split}_grouped"] = impute_scores(
            lab, model, config, split, args, args.groups, keep=kept_grouped
        )
        results[f"{split}_change"] = paired_change(
            results[split], results[f"{split}_grouped"]
        )
    if args.joint:
        note("scoring")
        results[f"{split}_joint"] = joint_report(lab, kept_one, kept_grouped, args)
    if args.save_draws is not None:
        save_draws(args.save_draws, lab, kept_one, kept_grouped)
    summary = {k: results[split][k] for k in ("crps", "mae", "linear_mae")}
    results["eval_seconds"] = time.time() - started
    note("done")
    text = json.dumps(results, indent=1)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(
        json.dumps(
            {
                "policy": args.policy,
                "fill": args.fill,
                "seed": args.seed,
                **summary,
            }
        )
    )


if __name__ == "__main__":
    main()
