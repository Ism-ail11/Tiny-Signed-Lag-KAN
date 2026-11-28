"""Fine-tune a compact model to use both clock-time and arc-length pose views."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .training import TrainingConfig, load_model, pack_results, train


def refine(dataset, cache, results, epochs, device="cpu", seed=17):
    source = Path(results) / "runs" / dataset / f"seed-{seed}"
    teacher = load_model(source / "dense" / "model.pt", device)
    origin = source / "tiny_articulated"
    base = load_model(origin / "model.pt", device)
    model = SignedLagKAN(replace(base.config, pose_views=2))
    cfg = TrainingConfig(**json.loads((origin / "metrics.json").read_text())["training"])
    config = replace(cfg, epochs=epochs, patience=epochs, lr=cfg.lr * 0.36,
                     blend=0.05, noise=cfg.noise * 0.8, arc_pose=False)
    data = FeatureData(cache, dataset)
    output = source / "tiny_dual_view"
    refined = train(model, data, config, output, seed, device, teacher=teacher, initial=base)
    pack_results(refined, data, config, Path(results) / "repeats" / dataset / "dual-view" / "int8",
                 seed, device, int8=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    refine(args.dataset, args.cache, args.results, args.epochs, args.device, args.seed)


if __name__ == "__main__":
    main()
