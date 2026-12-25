"""Build the exchange-rate data set: 8 daily currency rates, 1990 to 2016.

    uv run python scripts/prepare_exchange.py --output data/exchange.npz

The file of Lai et al. (LSTNet, 2018), which the forecasting literature calls
"exchange": the daily rates of eight currencies against the US dollar, 7,588
days, no gaps. The series are close to random walks, so a straight line between
the two ends of a gap is hard to beat. It is here as the data set without
structure of ``scripts/report_regime_test.py``.

``--source`` accepts a URL or a local copy of ``exchange_rate.txt.gz``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

URL = (
    "https://github.com/laiguokun/multivariate-time-series-data/raw/master/"
    "exchange_rate/exchange_rate.txt.gz"
)
# The order of the columns, from the LSTNet release.
CURRENCIES = ("AUD", "GBP", "CAD", "CHF", "CNY", "JPY", "NZD", "SGD")


def read_rates(source: str) -> np.ndarray:
    """The rates as ``(days, currencies)``."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source) as response:
            raw = response.read()
    else:
        raw = Path(source).read_bytes()
    text = gzip.decompress(raw).decode()
    values = np.asarray(
        [[float(part) for part in line.split(",")] for line in text.split()],
        dtype=np.float64,
    )
    if values.ndim != 2 or values.shape[1] != len(CURRENCIES):
        raise SystemExit(f"expected {len(CURRENCIES)} columns, got {values.shape}")
    if not np.isfinite(values).all():
        raise SystemExit("the file holds values that are not numbers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/exchange.npz"))
    parser.add_argument("--source", default=URL, help="URL or local .txt.gz")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")
    values = read_rates(args.source)
    config = {
        "source": URL,
        "dataset": "lstnet_exchange_rate",
        "description": "daily rates of 8 currencies against the US dollar",
        "freq": "D",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values.shape[0]),
        "n_channels": int(values.shape[1]),
        "channels": list(CURRENCIES),
        "item_id": "exchange",
        "citation": (
            "Lai et al., Modeling long- and short-term temporal patterns with "
            "deep neural networks, SIGIR 2018."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values[None, :, :],
        times=np.arange(values.shape[0], dtype=np.float64),
        channels=np.asarray(CURRENCIES),
        config=json.dumps(config, sort_keys=True),
    )
    tmp.replace(args.output)
    print(json.dumps({"output": str(args.output), "shape": [1, *values.shape]}))


if __name__ == "__main__":
    main()
