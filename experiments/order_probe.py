"""Verify signed order and pace properties on matched synthetic trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np

from datasets_preprocessing.lags import lag_distributions


def matched_probe():
    a = np.zeros((3, 22))
    b = np.zeros_like(a)
    a[:, [0, 3]] = [[0, 0], [1, 0], [1, 1]]
    b[:, [0, 3]] = [[0, 0], [0, 1], [1, 1]]
    stretched = a[[0, 1, 1, 1, 1, 1, 2]]
    def lag(points, arc=True):
        return lag_distributions(points, np.ones_like(points), bins=48,
                                 arc=arc, pair_indices=(0,))[0]
    first, second = lag(a), lag(b)
    axis = np.linspace(-1, 1, len(first))
    return {
        "description": "Synthetic two-channel mechanism check with identical endpoints and total movement.",
        "offsets": axis.tolist(),
        "first_then_second": first.tolist(), "second_then_first": second.tolist(),
        "precedence_mean": float(first @ axis), "reversed_mean": float(second @ axis),
        "unsigned_max_difference": float(np.max(np.abs(
            (first + first[::-1]) / 2 - (second + second[::-1]) / 2
        ))),
        "arc_change_under_added_pause": float(np.abs(lag(a) - lag(stretched)).sum()),
        "clock_change_under_added_pause": float(np.abs(lag(a, False) - lag(stretched, False)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/synthetic_order_probe.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(matched_probe(), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
