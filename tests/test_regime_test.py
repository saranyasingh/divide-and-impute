"""The regime test: the staggered mask, its data sets and its sweep settings."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = load("run_imputation")
suite = load("run_grouped_suite")
size = load("run_csdi_size")
regime = load("report_regime_test")


def test_stagger_keeps_each_channel_and_separates_them():
    # The block pattern: 13 steps hidden in every channel after 12 observed.
    together = np.tile(np.arange(250)[:, None] % 25 < 12, (1, 8))
    apart = lab.stagger(together, 25)
    # Every channel keeps its observed share and its gap lengths.
    assert np.array_equal(apart.sum(axis=0), together.sum(axis=0))
    assert np.array_equal(apart[:, 0], together[:, 0])
    for channel in range(8):
        # A gap that the shift wraps around the end of the series is cut in two.
        lengths = np.asarray(lab.gap_lengths(apart[:, [channel]]))
        assert lengths.max() == 13 and (lengths != 13).sum() <= 2
    # Before, all channels are hidden together; after, never.
    assert (~together).all(axis=1).any()
    assert not (~apart).all(axis=1).any()


def test_staggered_data_sets_differ_from_their_twin_by_the_flag_only():
    for name, twin in (
        ("solar_staggered", "solar"),
        ("electricity_staggered", "electricity"),
    ):
        own = size.job_arguments(name, "pristi", "cuda", smoke=True)
        other = size.job_arguments(twin, "pristi", "cuda", smoke=True)
        assert [word for word in own if word != "--stagger"] == other
        assert suite.DATASETS[name]["file"] == suite.DATASETS[twin]["file"]


def test_settings_cover_both_samplers_and_group_staggered_sets_by_runs():
    sweep = load("sweep_sampler")
    for dataset in regime.DATASETS:
        for model in regime.MODELS:
            names = regime.settings(dataset, model)
            assert len(names) == len(set(names)) == 7
            parsed = [sweep.parse_setting(name) for name in names]
            assert {p["eta"] for p in parsed} == {0.0, 1.0}
            modes = {p["mode"] for p in parsed if p["k"] > 1}
            assert modes == ({"runs"} if regime.staggered(dataset) else {"spans"})
            third = -(-regime.chain(model) // 3)
            assert {p["s"] for p in parsed} == {None, third}


def test_predictions_follow_the_mask_and_the_measured_structure():
    assert regime.prediction("solar", "pristi", 0.4) == "gain"
    assert regime.prediction("solar", "csdi", 0.4) == "small"
    assert regime.prediction("solar", "pristi", 0.9) == "flat"
    assert regime.prediction("solar", "pristi", 0.6) == ""
    assert regime.prediction("solar_staggered", "pristi", 0.4) == "flat"
    assert regime.prediction("solar", "sssd", 0.4) == ""
    gain = {"mean": -9.0, "seeds": [-8.0, -9.0, -10.0], "se": 1.0}
    mixed = {"mean": -6.0, "seeds": [-12.0, -7.0, 1.0], "se": 1.0}
    assert regime.verdict("gain", gain, gain) == "as predicted"
    assert regime.verdict("gain", mixed, mixed) == "NOT as predicted"
    assert regime.verdict("flat", gain, gain) == "NOT as predicted"
    assert regime.verdict("small", mixed, gain) == "as predicted"
    assert regime.verdict("small", gain, mixed) == "NOT as predicted"
    assert regime.verdict("", gain, gain) == "no prediction"
    assert regime.verdict("gain", None, None) == "not run"
