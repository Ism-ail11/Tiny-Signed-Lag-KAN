"""Improve signer transfer with local and global pose context and soft teaching targets."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .optimize import RECIPES, completed, copy_parameters, export_trial, read_config
from .training import load_model, predict, teacher_targets, train


RECIPES_BY_VARIANT = {
    "attention": {"epochs": 36, "lr": 0.0014, "patience": 14, "viewpoint_noise": 0.10},
    "viewpoint": {"epochs": 48, "lr": 0.0018, "patience": 17, "viewpoint_noise": 0.14},
    "distill": {"epochs": 30, "lr": 0.0012, "patience": 12, "viewpoint_noise": 0.06},
}


def refinement_targets(reference, directory, data, config, device):
    targets = teacher_targets(reference, data, device, config, False, reference.config.pairs)
    indices = data.splits["train"]
    source = targets[0][indices]
    scale = np.maximum((source - source.mean(1, keepdims=True)).std(), 1e-6)
    scores = []
    for method in ("temporal_cnn", "bidirectional_gru", "pose_transformer"):
        model = load_model(directory / f"baseline_{method}/model.pt", device)
        logits, _ = predict(model, data, "train", device, config.batch)
        logits -= logits.mean(1, keepdims=True)
        scores.append(logits * (scale / max(logits.std(), 1e-6)))
    targets[0][indices] = 0.45 * source + 0.55 * np.mean(scores, axis=0)
    return targets


def load_combined_teacher(directory, device):
    trials = []
    for folder in sorted(directory.glob("tiny_pose_*_int8")):
        if completed(folder, "model.int8.npz"):
            record = json.loads((folder / "metrics.json").read_text())
            validation = record["validation"]
            trials.append(((validation["top1"], -validation["nll"]), folder))
    if not trials:
        raise FileNotFoundError("Run experiments.combine_pose before distilling pose context.")
    _, choice = max(trials, key=lambda entry: entry[0])
    print(f"Distilling training predictions from {choice.name}", flush=True)
    return load_int8(choice / "model.int8.npz", device)


def fit(dataset, variant, cache, results, device, seed, force=False):
    anchor = results / "runs" / dataset / "seed-17"
    folder = results / "runs" / dataset / f"seed-{seed}"
    name = f"tiny_{variant}_refined"
    floating = folder / name
    artifact = folder / f"{name}_int8"
    if not force and completed(artifact, "model.int8.npz"):
        return

    data = FeatureData(cache, dataset)
    if not force and completed(floating, "model.pt"):
        model, config = load_model(floating / "model.pt", device), read_config(floating)
    else:
        reference = load_int8(anchor / "tiny_cnn_initialized_qat_int8/model.int8.npz", device)
        base = load_int8(anchor / "tiny_int8/model.int8.npz", device) if variant == "viewpoint" else reference
        spec = replace(base.config, pose_views=2,
                       pose_kind="temporal_attention" if variant == "attention" else "temporal")
        config = replace(RECIPES[dataset], **RECIPES_BY_VARIANT[variant], temperature=2.4,
                         label_smoothing=0.025, noise=0.038, aux_lag=0.09, alpha=0.34, attribution=8.0,
                         kinematic_augment=True, sample_pose_view=True, pretrained_lr_scale=0.72,
                         validation_only=True)
        torch.manual_seed(seed)
        model = SignedLagKAN(spec)
        pretrained = copy_parameters(model, base)
        if variant == "distill":
            config = replace(config, alpha=0.60, weight_decay=0.008, noise=0.026,
                             blend=0.08, sample_pose_view=False)
            reference = load_combined_teacher(anchor, device)
            targets = teacher_targets(reference, data, device, config, False, model.config.pairs)
        else:
            targets = refinement_targets(reference, anchor, data, config, device)
        model = train(model, data, config, floating, seed, device, teacher=reference,
                      targets=targets, pretrained_parameters=pretrained)
    export_trial(model, data, config, floating, artifact, seed, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--variant", default="attention", choices=RECIPES_BY_VARIANT)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    fit(args.dataset, args.variant, args.cache, args.results, args.device, args.seed, args.force)


if __name__ == "__main__":
    main()
