"""Train independent recognition baselines on the prepared benchmark splits."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from proposed_model.network import ModelConfig, SignedLagKAN

from .data import FeatureData
from .optimize import RECIPES, completed
from .svm_baseline import CHECKPOINT as SVM_CHECKPOINT, fit_svm
from .training import train


BASELINES = {
    "temporal_cnn": ("temporal", "Temporal CNN"),
    "bidirectional_gru": ("gru", "Bidirectional GRU"),
    "pose_transformer": ("transformer", "Pose Transformer"),
    "hand_stgcn": ("hand_stgcn", "Hand ST-GCN"),
    "inceptiontime": ("inceptiontime", "InceptionTime-style CNN"),
    "temporal_mixer": ("temporal_mixer", "Temporal MLP-Mixer"),
    "rbf_svm": (None, "RBF-SVM (pose + lag)"),
}


def checkpoint_name(method):
    return SVM_CHECKPOINT if BASELINES[method][0] is None else "model.pt"


def fit_baselines(dataset, cache, results, seed, methods, epochs=None, device="cpu",
                  force=False):
    data = FeatureData(cache, dataset)
    destination = results / "runs" / dataset / f"seed-{seed}"
    config = replace(RECIPES[dataset], label_smoothing=0.04, aux_lag=0.0,
                     kinematic_augment=True, sample_pose_view=True)
    if epochs is not None:
        config = replace(config, epochs=epochs)
    for method in methods:
        name = f"baseline_{method}"
        folder = destination / name
        encoder, _ = BASELINES[method]
        if not force and completed(folder, checkpoint_name(method)):
            continue
        if encoder is None:
            fit_svm(data, folder, seed)
            continue
        spec = ModelConfig(
            data.num_classes, data.pose.shape[-1], data.lag.shape[-1], (), mode="pose",
            pose_kind=encoder, pose_views=2, pose_width=64, pose_rank=64, dropout=0.17,
            pose_stride=2 if encoder == "hand_stgcn" else 1,
        )
        torch.manual_seed(seed)
        model = SignedLagKAN(spec)
        train(model, data, config, folder, seed, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, help="Epoch cap for the neural baselines.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--methods", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    fit_baselines(args.dataset, args.cache, args.results, args.seed, args.methods, args.epochs,
                  args.device, args.force)


if __name__ == "__main__":
    main()
