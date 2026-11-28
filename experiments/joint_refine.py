"""Jointly fine-tune the calibrated pose and signed-lag streams before INT8 export."""

import argparse
import json
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8

from .data import FeatureData
from .optimize import completed, export_trial, read_config
from .training import TrainingConfig, load_model, train


def select_initialization(folder, family):
    candidates = []
    for source in sorted(folder.glob("tiny_view_mix_*_int8")):
        is_extended = source.name.endswith("_graph_extension_int8")
        if is_extended != (family == "graph") or not completed(source, "model.int8.npz"):
            continue
        record = json.loads((source / "metrics.json").read_text())
        scores = record["validation"]
        candidates.append(((scores["top1"], -scores["nll"], -record["checkpoint_bytes"]), source))
    if not candidates:
        raise FileNotFoundError(f"Calibrate the {family} pose blend first.")
    return max(candidates, key=lambda candidate: candidate[0])[1]


def fit(dataset, family, cache, results, seed=17, force=False):
    folder = results / "runs" / dataset / f"seed-{seed}"
    trial = folder / f"tiny_joint_{family}"
    artifact = trial.with_name(f"{trial.name}_int8")
    if not force and completed(artifact, "model.int8.npz"):
        return

    data = FeatureData(cache, dataset)
    if not force and completed(trial, "model.pt"):
        model, config = load_model(trial / "model.pt"), read_config(trial)
    else:
        initial = select_initialization(folder, family)
        source = initial / "model.int8.npz"
        teacher = load_int8(source)
        model = load_int8(source)
        config = TrainingConfig(
            epochs=12, patience=8, batch=64, lr=0.00033, weight_decay=0.009,
            alpha=0.45, attribution=4.0, temperature=2.2, label_smoothing=0.018,
            noise=0.025, aux_lag=0.02, qat=True, kinematic_augment=True,
            viewpoint_noise=0.055, ema_decay=0.98, view_consistency=0.10, validation_only=True,
        )
        print(f"Joint refinement starts from {initial.name}", flush=True)
        model = train(model, data, config, trial, seed, teacher=teacher)
    export_trial(model, data, config, trial, artifact, seed, "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--family", choices=("compact", "graph"), required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    fit(args.dataset, args.family, args.cache, args.results, args.seed, args.force)


if __name__ == "__main__":
    main()
