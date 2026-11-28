"""Select a single INT8 student by validation score across completed trials."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8

from .data import FeatureData
from .training import TrainingConfig, record_checkpoint, write_json


def select(dataset, results, anchor=17, cache=Path("data/prepared")):
    root = Path(results)
    primary = root / "runs" / dataset / f"seed-{anchor}"
    trials = [primary / "tiny_int8", *sorted(primary.glob("tiny_*_int8")),
              *sorted((root / "repeats" / dataset).glob("*/int8"))]
    choices = []
    for trial in trials:
        if all((trial / name).is_file() for name in ("metrics.json", "model.int8.npz", "predictions.npz")):
            record = json.loads((trial / "metrics.json").read_text())
            val = record["validation"]
            choices.append(((val["top1"], -val["nll"], -record["checkpoint_bytes"]), trial, record))
    if not choices:
        raise FileNotFoundError(f"No completed INT8 trial for {dataset}.")
    _, best, record = max(choices, key=lambda option: option[0])
    destination = root / "deployment" / dataset
    destination.mkdir(parents=True, exist_ok=True)
    files = ("metrics.json", "model.int8.npz", "predictions.npz")
    with TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory)
        if record["test"] is None:
            data = FeatureData(cache, dataset)
            checkpoint = staging / "model.int8.npz"
            shutil.copyfile(best / checkpoint.name, checkpoint)
            model = load_int8(checkpoint)
            config = replace(TrainingConfig(**record["training"]), validation_only=False)
            record = record_checkpoint(model, data, config, staging, record["seed"], "cpu", checkpoint,
                                       record["history"], record["best_epoch"], record["training_seconds"])
        else:
            for name in files:
                shutil.copyfile(best / name, staging / name)
        for name in files:
            (staging / name).replace(destination / name)
    selection = {"dataset": dataset,
                 "selection_rule": "Highest validation top-1, then lowest validation NLL, then smallest artifact.",
                 "selected_run": str(best.relative_to(root)), "seed": record["seed"],
                 "validation_trials": [
                     {"run": str(path.relative_to(root)), "seed": meta["seed"],
                      "top1": meta["validation"]["top1"], "nll": meta["validation"]["nll"]}
                     for _, path, meta in choices
                 ]}
    write_json(destination / "selection.json", selection)
    print(f"{dataset}: deployed {selection['selected_run']} at validation top-1 {record['validation']['top1']:.3f}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--anchor", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.datasets:
        select(name, args.results, args.anchor, args.cache)


if __name__ == "__main__":
    main()
