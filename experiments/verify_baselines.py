"""Verify comparison results by reloading every baseline checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from datasets_preprocessing.sources import DATASETS

from .baselines import BASELINES, checkpoint_name
from .data import FeatureData
from .metrics import compute
from .svm_baseline import predict_saved
from .training import load_model, predict, write_json


def verify(cache, results, seed):
    records = []
    for dataset in DATASETS:
        data = FeatureData(cache, dataset)
        for method, (encoder, _) in BASELINES.items():
            folder = results / "runs" / dataset / f"seed-{seed}" / f"baseline_{method}"
            checkpoint = folder / checkpoint_name(method)
            expected = json.loads((folder / "metrics.json").read_text())
            if encoder is None:
                logits, labels = predict_saved(checkpoint, data, "test")
            else:
                model = load_model(checkpoint)
                logits, labels = predict(model, data, "test", "cpu", expected["training"]["batch"])
            with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
                actual = compute(logits, labels, float(saved["validation_temperature"]))
                matches = (np.array_equal(saved["indices"], data.splits["test"])
                           and np.array_equal(saved["labels"], labels)
                           and np.array_equal(saved["decisions"], logits.argmax(1)))
            matches = bool(matches and checkpoint.stat().st_size == expected["checkpoint_bytes"]
                           and all(np.isclose(actual[key], expected["test"][key])
                                   for key in ("top1", "top5", "macro_f1", "n")))
            records.append({"dataset": dataset, "method": method, "test_clips": len(labels),
                            "top1": actual["top1"], "top5": actual["top5"], "macro_f1": actual["macro_f1"],
                            "matches_logged_test": matches})
            print(f"{dataset}/{method}: {actual['top1']:.4f} top-1 · verified={matches}", flush=True)
    write_json(results / "baseline_verification.json", records)
    if not all(record["matches_logged_test"] for record in records):
        raise SystemExit("A baseline evaluation differs from its saved metrics or decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    verify(args.cache, args.results, args.seed)


if __name__ == "__main__":
    main()
