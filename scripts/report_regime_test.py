"""The regime test: where does grouped sampling help? Predictions and verdicts.

    uv run python scripts/report_regime_test.py

The claim under test, made from the six data sets of the paper: grouped
sampling improves on one-shot sampling when (1) the channels are hidden
together, so a hidden cell has no other channel observed at its time step,
(2) the data have structure a model can use, so the model beats a straight
line across the gap by a wide margin, and (3) the model is PriSTI. Without (1)
or without (2) it changes little. For CSDI the gain is smaller than PriSTI's.
SSSD gained where it was a weak model and not elsewhere; no rule was found for
it, so it is reported without a prediction.

The data sets here (``run_grouped_suite.DATASETS``) were not used to make the
claim, and the predictions below were fixed before any of them was run:

- ``solar``, ``taxi``, ``exchange``: the gap mask of the paper, which hides
  all channels together. Expected structure: strong for ``solar``, none for
  ``exchange`` (a straight line is hard to beat on a random walk), in between
  for ``taxi``. The structure is measured, not assumed: it is the error of the
  one-shot model's median divided by the error of the straight line
  (``skill``), strong below ``STRONG`` and none above ``NONE``.
- ``solar_staggered``, ``electricity_staggered``: the same gaps, shifted in
  time channel by channel, so (1) fails and nothing else changes. Span
  grouping has a single group there, so these two are grouped by runs.

Every pair of data set and model is compared four ways, each time grouped
against one-shot sampling from the same trained model, on the fair CRPS
(``A - S / 2``, which does not reward draws that are only narrower):

- with the sampler of the paper (DDPM) and with the deterministic one (DDIM,
  ``eta=0``), so that a gain that is only a repair of the DDPM sampler shows;
- at equal draws (grouped costs three times the model calls) and at equal
  compute (grouped takes a third of the steps).

The verdict of a pair is read from the equal-draws column of each sampler,
which is the comparison the claim was made on. Negative is better.

Inputs: ``<root>/<run folder>/seed<k>.json`` of ``scripts/run_csdi_size.py``
(for the skill) and ``<root>/sampler_sweep/<run folder>/seed<k>.json`` of
``scripts/sweep_sampler.py`` with the settings of ``settings()`` below.
``scripts/cluster/submit_regime_test.sh`` runs both. The table is printed and
written to ``<root>/regime_test.md``.

``--print-settings DATASET MODEL`` prints the sweep settings of one pair, for
the submit script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))
import run_csdi_size as size  # noqa: E402
import run_grouped_suite as suite  # noqa: E402

from divide_and_impute.grouped_sampling import paired_score_change  # noqa: E402
from divide_and_impute.observation_masks import N_CROSS, N_DENSITY  # noqa: E402

DATASETS = ("solar", "taxi", "exchange", "solar_staggered", "electricity_staggered")
MODELS = ("csdi", "pristi", "sssd")
LABEL = {"csdi": "CSDI", "pristi": "PriSTI", "sssd": "SSSD"}

# Fixed before the runs. Skill = model MAE / straight-line MAE.
STRONG, NONE = 0.5, 0.8  # structure: strong below STRONG, none above NONE
GAIN = -5.0  # "gains": mean change at most this, and better in every seed
FLAT = 2.0  # "no change": mean change within this of zero
EXPECTED_STRUCTURE = {"solar": "strong", "taxi": "between", "exchange": "none"}

# name, grouped setting, one-shot setting; {m} is the grouping, {t} a third of
# the steps.
CONTRASTS = (
    ("DDPM, equal draws", "k=3{m}", "k=1"),
    ("DDPM, equal compute", "k=3{m},s={t}", "k=1"),
    ("DDIM, equal draws", "k=3{m},eta=0", "k=1,eta=0"),
    ("DDIM, equal compute", "k=3{m},s={t},eta=0", "k=1,eta=0"),
)
# One-shot against one-shot: what the sampler and the step count do alone.
REFERENCES = (
    ("One-shot DDIM v. DDPM", "k=1,eta=0", "k=1"),
    ("One-shot DDPM, a third of the steps", "k=1,s={t}", "k=1"),
)
VERDICT_OF = {"DDPM": "DDPM, equal draws", "DDIM": "DDIM, equal draws"}


def staggered(dataset: str) -> bool:
    return "--stagger" in suite.DATASETS[dataset]["lab"].split()


def chain(model: str) -> int:
    own = suite.MODELS[model]
    return int(own[own.index("--diffusion-steps") + 1])


def fill(template: str, dataset: str, model: str) -> str:
    mode = ",mode=runs" if staggered(dataset) else ""
    return template.format(m=mode, t=-(-chain(model) // 3))


def settings(dataset: str, model: str) -> list[str]:
    """The sweep settings the report reads for one pair, each once."""
    names = []
    for _, new, old in CONTRASTS + REFERENCES:
        for template in (old, new):
            name = fill(template, dataset, model)
            if name not in names:
                names.append(name)
    return names


def load(folder: Path) -> dict[int, dict]:
    return {
        int(path.stem[4:]): json.loads(path.read_text())
        for path in sorted(folder.glob("seed[0-9].json"))
    }


def baseline(trained: dict[int, dict], scored: str) -> tuple[float, float]:
    """Skill of the one-shot model, and the share of scored cells that have no
    other channel observed at their time step. Mean of the seeds."""
    skills, alone = [], []
    for result in trained.values():
        one_shot = result.get(scored)
        if not one_shot:
            continue
        skills.append(one_shot["mae"] / one_shot["linear_mae"])
        cells = {int(code): n for code, (n, _) in one_shot["by_geometry"].items()}
        none = sum(n for code, n in cells.items() if code // N_DENSITY % N_CROSS == 0)
        alone.append(none / max(sum(cells.values()), 1))
    if not skills:
        return float("nan"), float("nan")
    return float(np.mean(skills)), float(np.mean(alone))


def fair_windows(result: dict) -> np.ndarray:
    return np.array(result["window_abs_error"]) - 0.5 * np.array(
        result["window_pair_distance"]
    )


def change(sweep: dict[int, dict], new: str, old: str, suffix: str) -> dict | None:
    """Fair CRPS of ``new`` against ``old`` in percent: each seed, their mean,
    and the standard error over the windows of all seeds."""
    seeds, first, second = [], [], []
    for result in sweep.values():
        a, b = result.get(old + suffix), result.get(new + suffix)
        if a is None or b is None:
            continue
        a, b = fair_windows(a), fair_windows(b)
        seeds.append(100 * float((b - a).sum() / a.sum()))
        first.append(a)
        second.append(b)
    if not seeds:
        return None
    pooled = paired_score_change(np.concatenate(first), np.concatenate(second))
    return {
        "seeds": seeds,
        "mean": float(np.mean(seeds)),
        "se": 100 * pooled["standard_error"],
    }


def structure(skill: float) -> str:
    if not np.isfinite(skill):
        return "unknown"
    return "strong" if skill < STRONG else "none" if skill > NONE else "between"


def prediction(dataset: str, model: str, skill: float) -> str:
    """What the claim predicts for the equal-draws change: gain, small, flat,
    or nothing ("")."""
    if model == "sssd":
        return ""
    if staggered(dataset):
        return "flat"
    kind = structure(skill)
    if kind == "none":
        return "flat"
    if kind == "strong":
        return "gain" if model == "pristi" else "small"
    return ""


def verdict(predicted: str, result: dict | None, pristi: dict | None) -> str:
    if result is None:
        return "not run"
    if not predicted:
        return "no prediction"
    mean = result["mean"]
    if predicted == "gain":
        held = mean <= GAIN and max(result["seeds"]) < 0
    elif predicted == "flat":
        held = abs(mean) < FLAT
    else:  # small: no loss, and less than PriSTI gains on the same data
        held = mean <= FLAT and (pristi is None or mean > pristi["mean"])
    return "as predicted" if held else "NOT as predicted"


PREDICTED = {
    "gain": f"gains (at most {GAIN:.0f}%, every seed)",
    "flat": f"no change (within {FLAT:.0f}%)",
    "small": f"no loss (at most +{FLAT:.0f}%), gains less than PriSTI",
    "": "none",
}


def number(value: float, form: str) -> str:
    return format(value, form) if np.isfinite(value) else "not run"


def cell(result: dict | None, seeds: bool = False) -> str:
    if result is None:
        return "not run"
    text = f"{result['mean']:+.1f}% ± {result['se']:.1f}"
    if seeds:
        text += " (" + ", ".join(f"{s:+.1f}" for s in result["seeds"]) + ")"
    return text


def report(root: Path, draws: int) -> str:
    suffix = "" if draws == 4 else f",n={draws}"
    rows = {}
    for dataset in DATASETS:
        scored = suite.DATASETS[dataset]["scored"]
        for model in MODELS:
            name = size.folder(dataset, model)
            sweep = load(root / "sampler_sweep" / name)
            skill, alone = baseline(load(root / name), scored)
            rows[dataset, model] = {
                "skill": skill,
                "alone": alone,
                "seeds": len(sweep),
                "changes": {
                    label: change(
                        sweep,
                        fill(new, dataset, model),
                        fill(old, dataset, model),
                        suffix,
                    )
                    for label, new, old in CONTRASTS + REFERENCES
                },
            }
    lines = [
        "# Regime test: grouped against one-shot sampling on new data sets",
        "",
        f"Change of the fair CRPS in percent, {draws} draws, mean of the seeds "
        "± the standard error over windows; negative is better. Skill is the "
        "one-shot model's MAE over the straight line's (structure: strong "
        f"below {STRONG}, none above {NONE}). Alone is the share of scored "
        "cells with no other channel observed at their time step. The "
        "staggered data sets are grouped by runs, the others by spans. "
        "Predictions and thresholds: the top of "
        "`scripts/report_regime_test.py`.",
        "",
        "## Verdicts",
        "",
        "| Data set | Model | Skill | Alone | Predicted | DDPM, equal draws | "
        "Verdict | DDIM, equal draws | Verdict |",
        "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
    ]
    tally = {sampler: [0, 0] for sampler in VERDICT_OF}
    for (dataset, model), row in rows.items():
        predicted = prediction(dataset, model, row["skill"])
        cells = []
        for sampler, label in VERDICT_OF.items():
            result = row["changes"][label]
            pristi = rows[dataset, "pristi"]["changes"][label]
            outcome = verdict(predicted, result, pristi)
            if outcome.endswith("as predicted"):
                tally[sampler][0] += outcome == "as predicted"
                tally[sampler][1] += 1
            cells += [cell(result, seeds=True), outcome]
        lines.append(
            f"| `{dataset}` | {LABEL[model]} | {number(row['skill'], '.2f')} | "
            f"{number(row['alone'], '.0%')} | {PREDICTED[predicted]} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [""]
    for sampler, (held, made) in tally.items():
        lines.append(
            f"- Against one-shot {sampler}: {held} of {made} predictions held."
        )
    lines += ["", "## Was the structure what was expected?", ""]
    for dataset, expected in EXPECTED_STRUCTURE.items():
        found = {m: structure(rows[dataset, m]["skill"]) for m in MODELS}
        text = ", ".join(f"{LABEL[m]} {kind}" for m, kind in found.items())
        lines.append(f"- `{dataset}`: expected {expected}; measured {text}.")
    every = CONTRASTS + REFERENCES
    lines += [
        "",
        "## All comparisons",
        "",
        "| Data set | Model | "
        + " | ".join(label for label, _, _ in CONTRASTS + REFERENCES)
        + " | Seeds |",
        "| --- | --- | " + " | ".join("---:" for _ in every) + " | ---: |",
    ]
    for (dataset, model), row in rows.items():
        lines.append(
            f"| `{dataset}` | {LABEL[model]} | "
            + " | ".join(cell(row["changes"][label]) for label, _, _ in every)
            + f" | {row['seeds']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=REPO / "outputs")
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument(
        "--print-settings", nargs=2, metavar=("DATASET", "MODEL"), default=None
    )
    args = parser.parse_args()
    if args.print_settings:
        print(" ".join(settings(*args.print_settings)))
        return
    text = report(args.root, args.draws)
    print(text)
    (args.root / "regime_test.md").write_text(text)
    print(f"wrote {args.root / 'regime_test.md'}")


if __name__ == "__main__":
    main()
