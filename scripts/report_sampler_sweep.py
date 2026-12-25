"""Tabulate the runs of ``scripts/sweep_sampler.py``.

    uv run python scripts/report_sampler_sweep.py            # every run folder
    uv run python scripts/report_sampler_sweep.py \
        outputs/sampler_sweep/traffic_csdi_size

For each run folder one table is printed and written to ``summary.md``, with a
row per sampler setting (mean of the finished seeds):

- ``calls``: model calls of one draw.
- ``CRPS``: the normalised CRPS of the paper's tables, at the run's draws.
- ``fair``: ``A - S / 2``, the ensemble CRPS without the term that depends on
  the number of draws (``A`` mean absolute error of a draw, ``S`` mean distance
  between two draws). A sampler whose draws are only narrower gains on CRPS at
  few draws and not on this.
- ``MAE``: error of the median draw. ``spread``: ``S``.
- ``tails``: share of true values outside the range of the draws. With n draws
  a calibrated sampler has 2 / (n + 1) (0.40 at 4 draws); more means the draws
  are too narrow.
- the change of CRPS at the run's draws and of the fair CRPS against the
  baseline setting (``--baseline``, default one-shot at all steps with the
  same number of draws), in percent with a standard error over the scored
  windows.

With more than one run folder an overview follows, written to
``outputs/sampler_sweep/overview.md``: one row per run folder with the change
of the fair CRPS against one-shot sampling at all steps, for the samplers that
cost a third of it (one-shot at a third of the steps, with and without noise
between the steps) and those that cost the same (one-shot at all steps without
noise, grouped at a third of the steps with and without noise), and the best
one-shot setting of the sweep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def load(folder: Path) -> dict[int, dict]:
    return {
        int(path.stem[4:]): json.loads(path.read_text())
        for path in sorted(folder.glob("seed[0-9].json"))
    }


def window_scores(result: dict, fair: bool) -> np.ndarray:
    """Per-window totals of the ensemble CRPS, at the run's draws or fair."""
    n = result["draws"]
    weight = 0.5 if fair else (n - 1) / (2 * n)
    return np.array(result["window_abs_error"]) - weight * np.array(
        result["window_pair_distance"]
    )


def change(seeds: dict, first: str, second: str, fair: bool):
    """Mean over the seeds of the change of ``second`` against ``first`` in
    percent, and a standard error that pools the seeds' per-window errors."""
    values, errors = [], []
    for run in seeds.values():
        if first not in run or second not in run:
            continue
        x, y = window_scores(run[first], fair), window_scores(run[second], fair)
        ratio = y.sum() / x.sum() - 1
        residual = (y - x) - ratio * x
        count = len(x)
        values.append(100 * ratio)
        errors.append(
            100 * np.sqrt(count / (count - 1) * np.sum(residual**2)) / abs(x.sum())
        )
    if not values:
        return None
    return float(np.mean(values)), float(
        np.sqrt(np.sum(np.square(errors))) / len(errors)
    )


def order(setting: str):
    """Sort key: draws, the other options, groups, steps."""
    parts = dict(part.split("=") for part in setting.split(","))
    rest = ",".join(f"{k}={v}" for k, v in parts.items() if k not in ("k", "s", "n"))
    return (
        int(float(parts.get("n", 4))),
        rest,
        int(parts.get("k", 1)),
        int(parts.get("s", 10**6)),
    )


def baseline_of(setting: str, settings: list[str]) -> str:
    """One-shot sampling at the most steps, with the draws of ``setting``."""
    draws = order(setting)[0]
    plain = [s for s in settings if order(s)[:3] == (draws, "", 1)]
    return max(plain, key=lambda s: order(s)[3]) if plain else settings[0]


def table(folder: Path, baseline: str | None) -> str | None:
    seeds = load(folder)
    if not seeds:
        return None
    settings = sorted({s for run in seeds.values() for s in run}, key=order)

    def mean(setting, key):
        return float(np.mean([r[setting][key] for r in seeds.values() if setting in r]))

    lines = [
        f"# {folder.name}: seeds {', '.join(str(s) for s in sorted(seeds))}",
        "",
        f"Changes are against `{baseline or 'one-shot at all steps, same draws'}`,"
        " in percent ± standard error.",
        "",
        "| setting | seeds | calls | CRPS | fair | MAE | spread | tails | CRPS change"
        " | fair change |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for setting in settings:
        count = sum(setting in run for run in seeds.values())
        a, s = mean(setting, "abs_error"), mean(setting, "pair_distance")
        tails = np.mean(
            [
                run[setting]["rank_histogram"][0] + run[setting]["rank_histogram"][-1]
                for run in seeds.values()
                if setting in run
            ]
        )
        cells = []
        for fair in (False, True):
            first = baseline or baseline_of(setting, settings)
            result = change(seeds, first, setting, fair)
            cells.append(
                "" if result is None else f"{result[0]:+.1f} ± {result[1]:.1f}"
            )
        lines.append(
            f"| `{setting}` | {count} | {mean(setting, 'calls'):.0f} "
            f"| {mean(setting, 'crps'):.4f} | {a - s / 2:.4f} "
            f"| {mean(setting, 'mae_median'):.4f} | {s:.4f} | {tails:.2f} "
            f"| {cells[0]} | {cells[1]} |"
        )
    return "\n".join(lines) + "\n"


def overview(folders: list[Path]) -> str | None:
    """The fair CRPS of the main samplers against one-shot at all steps."""
    head = (
        "one-shot T/3",
        "one-shot T/3, eta=0",
        "one-shot T, eta=0",
        "grouped T/3",
        "grouped T/3, eta=0",
        "best one-shot",
    )
    rows = []
    for folder in folders:
        seeds = load(folder)
        settings = sorted({s for run in seeds.values() for s in run}, key=order)
        for draws in sorted({order(s)[0] for s in settings}):
            here = {order(s)[1:]: s for s in settings if order(s)[0] == draws}
            chain = max((key[2] for key in here if key[:2] == ("", 1)), default=None)
            if chain is None or chain == 10**6:
                continue
            first, third = here[("", 1, chain)], -(-chain // 3)
            keys = (
                ("", 1, third),
                ("eta=0", 1, third),
                ("eta=0", 1, chain),
                ("", 3, third),
                ("eta=0", 3, third),
            )
            cells = []
            for key in keys:
                result = change(seeds, first, here[key], True) if key in here else None
                cells.append(
                    "" if result is None else f"{result[0]:+.1f} ± {result[1]:.1f}"
                )
            one_shot = [
                (change(seeds, first, s, True), s)
                for key, s in here.items()
                if key[1] == 1 and key[0] in ("", "eta=0")
            ]
            one_shot = [(r[0], r[1], s) for r, s in one_shot if r is not None]
            best = min(one_shot) if one_shot else None
            cells.append("" if best is None else f"{best[0]:+.1f} (`{best[2]}`)")
            rows.append(
                f"| {folder.name} | {draws} | {len(seeds)} | "
                + " | ".join(cells)
                + " |"
            )
    if not rows:
        return None
    lines = [
        "# Sampler sweep: overview",
        "",
        "Change of the fair CRPS against one-shot sampling at all steps (T), in"
        " percent ± standard error, mean of the finished seeds. Negative is"
        " better. `eta=0` is the deterministic sampler. One-shot at T/3 costs a"
        " third of the model calls of the other columns.",
        "",
        "| run | draws | seeds | " + " | ".join(head) + " |",
        "|---|---|---|" + "---|" * len(head),
    ]
    return "\n".join(lines + rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--baseline", default=None)
    args = parser.parse_args()
    root = REPO / "outputs" / "sampler_sweep"
    folders = args.folders or sorted(
        path
        for path in root.glob("*")
        if path.is_dir() and not path.name.endswith("_smoke")
    )
    for folder in folders:
        text = table(folder, args.baseline)
        if text is None:
            continue
        (folder / "summary.md").write_text(text)
        print(text)
    if len(folders) > 1:
        text = overview(folders)
        if text is not None:
            (root / "overview.md").write_text(text)
            print(text)


if __name__ == "__main__":
    main()
