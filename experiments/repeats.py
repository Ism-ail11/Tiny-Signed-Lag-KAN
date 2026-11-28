"""Independent student initializations with a fixed dense teacher and split."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .training import TrainingConfig, load_model, pack_results, train, write_json


def repeat(dataset, cache, results, anchor, seeds, epochs, device):
    result = Path(results)
    directory = result / "runs" / dataset / f"seed-{anchor}"
    teacher = load_model(directory / "dense" / "model.pt", device)
    winner = json.loads((directory / "selection.json").read_text())["fp32_variant"]
    chosen = directory / winner
    source = load_model(chosen / "model.pt", device)
    config = TrainingConfig(**json.loads((chosen / "metrics.json").read_text())["training"])
    config = replace(config, epochs=epochs, patience=max(8, epochs // 3))
    data = FeatureData(cache, dataset)
    records = []
    for seed in seeds:
        home = result / "repeats" / dataset / f"seed-{seed}"
        torch.manual_seed(seed)
        base = SignedLagKAN(source.config)
        model = train(base, data, config, home / "fp32", seed, device, teacher=teacher,
                      checkpoint=False)
        final = pack_results(model, data, config, home / "int8", seed, device, int8=True)
        records.append({"seed": seed, "top1": final["test"]["top1"],
                        "top5": final["test"]["top5"], "val_top1": final["validation"]["top1"]})
    summary = {"anchor_teacher_seed": anchor, "development_model": winner, "epochs": epochs, "seeds": records}
    write_json(result / "repeats" / dataset / f"summary_{winner}.json", summary)
    write_json(result / "repeats" / dataset / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--anchor", type=int, default=17)
    parser.add_argument("--seeds", type=int, nargs="+", default=[29, 43])
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    repeat(args.dataset, args.cache, args.results, args.anchor, args.seeds, args.epochs, args.device)


if __name__ == "__main__":
    main()
