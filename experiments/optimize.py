"""Train the compact Signed-Lag KAN with the kinematic pose encoder."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .training import TrainingConfig, load_model, pack_results, train


RECIPES = {
    "lsa64": TrainingConfig(epochs=58, batch=96, lr=0.0032, patience=16, noise=0.041,
                            blend=0.16, ema_decay=0.95),
    "libras_ufop": TrainingConfig(epochs=72, batch=64, lr=0.0029, patience=19, noise=0.044,
                                  blend=0.16, ema_decay=0.95),
}


def copy_parameters(model, source, select=lambda name: True):
    """Copy compatible weights and return the names to train at a lower rate."""
    target = model.state_dict()
    weights = {name: value for name, value in source.state_dict().items()
               if select(name) and name in target and target[name].shape == value.shape}
    model.load_state_dict(weights, strict=False)
    return set(weights)


def completed(directory, checkpoint):
    return all((directory / name).is_file() for name in ("metrics.json", "predictions.npz", checkpoint))


def read_config(folder):
    return TrainingConfig(**json.loads((folder / "metrics.json").read_text())["training"])


def optimize(dataset, cache, results, seed, epochs=None, device="cpu",
             force=False, single_view=False, pose_initialization="kinematic", qat_epochs=0):
    path = results / "runs" / dataset / f"seed-{seed}"
    name = "tiny_kinematic"
    if pose_initialization == "temporal":
        name = "tiny_tuned_pose"
    elif pose_initialization == "temporal-cnn":
        name = "tiny_cnn_initialized"
    elif pose_initialization == "transformer":
        name = "tiny_transformer_initialized"
    if single_view:
        name += "_elapsed"
    folder = path / name
    artifact = path / f"{name}_int8"
    quantized = path / f"{name}_qat_int8"
    export = force or not completed(artifact, "model.int8.npz")
    export_qat = qat_epochs and (force or not completed(quantized, "model.int8.npz"))
    if not (export or export_qat):
        return

    data = FeatureData(cache, dataset)
    anchor = results / "runs" / dataset / "seed-17"
    source = initial_student(dataset, results, anchor, device)
    teacher = source if pose_initialization == "transformer" else load_model(anchor / "dense/model.pt", device)
    if export:
        if not force and completed(folder, "model.pt"):
            model = load_model(folder / "model.pt", device)
            config = read_config(folder)
        else:
            model, config, pretrained = initialize_candidate(
                dataset, results, source, seed, device, single_view, pose_initialization,
            )
            if epochs is not None:
                config = replace(config, epochs=epochs)
            model = train(model, data, config, folder, seed, device, teacher=teacher,
                          pretrained_parameters=pretrained)
        export_trial(model, data, config, folder, artifact, seed, device)
    if export_qat:
        original = load_model(folder / "model.pt", device)
        qat_folder = path / f"{name}_qat"
        if not force and completed(qat_folder, "model.pt"):
            trained = load_model(qat_folder / "model.pt", device)
            qat = read_config(qat_folder)
        else:
            fp32 = read_config(folder)
            qat = replace(fp32, epochs=qat_epochs, patience=qat_epochs, qat=True,
                          lr=fp32.lr * 0.18, ema_decay=0, noise=fp32.noise * 0.55,
                          blend=0, pretrained_lr_scale=1)
            trained = train(SignedLagKAN(original.config), data, qat, qat_folder, seed, device,
                            teacher=teacher, initial=original)
        export_trial(trained, data, qat, qat_folder, quantized, seed, device)


def initial_student(dataset, results, anchor, device):
    path = (results / "repeats/lsa64/seed-43/int8/model.int8.npz" if dataset == "lsa64"
            else anchor / "tiny_int8/model.int8.npz")
    return load_int8(path, device)


def initialize_candidate(dataset, results, source, seed, device, single_view, pose_initialization):
    spec = replace(source.config, pose_views=1 if single_view else 2)
    pose_donor = None
    if pose_initialization == "kinematic":
        spec = replace(spec, pose_kind="kinematic", pose_width=64, pose_rank=64, dropout=0.17)
    elif pose_initialization in ("temporal-cnn", "transformer"):
        anchor = results / "runs" / dataset / "seed-17"
        method = "temporal_cnn" if pose_initialization == "temporal-cnn" else "pose_transformer"
        pose_donor = load_model(anchor / f"baseline_{method}/model.pt", device)
        spec = replace(spec, pose_kind=pose_donor.config.pose_kind,
                       pose_width=pose_donor.config.pose_width, pose_rank=pose_donor.config.pose_rank)
    config = replace(RECIPES[dataset], alpha=0.16, attribution=8.0, label_smoothing=0.04,
                     aux_lag=0.08, kinematic_augment=True, sample_pose_view=not single_view,
                     pretrained_lr_scale=0.55)
    if pose_initialization != "kinematic":
        config = replace(config, epochs=38, patience=13, lr=0.0015, noise=0.035,
                         blend=0.10, pretrained_lr_scale=0.85)
    if pose_donor is not None:
        config = replace(config, alpha=0.07, aux_lag=0.06, label_smoothing=0.025)
    if pose_initialization == "transformer":
        config = replace(config, lr=0.0011, noise=0.055, patience=14, blend=0.14)
    torch.manual_seed(seed)
    model = SignedLagKAN(spec)
    pretrained = copy_parameters(model, source)
    if pose_donor is not None:
        pretrained |= copy_parameters(model, pose_donor, lambda name: name.startswith("pose_encoder."))
        with torch.no_grad():
            model.class_mix.mul_(0.35)
            model.lag_bias.mul_(0.35)
    return model, config, pretrained


def export_trial(model, data, config, folder, artifact, seed, device):
    record = json.loads((folder / "metrics.json").read_text())
    pack_results(model, data, config, artifact, seed, device, history=record["history"],
                 best_epoch=record["best_epoch"], elapsed=record["training_seconds"], int8=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--single-view", action="store_true")
    parser.add_argument("--pose-initialization", default="kinematic",
                        choices=("kinematic", "temporal", "temporal-cnn", "transformer"))
    parser.add_argument("--qat-epochs", type=int, default=0,
                        help="Fine-tuning epochs with simulated INT8 weights.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.qat_epochs < 0:
        parser.error("--qat-epochs must be nonnegative.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    optimize(args.dataset, args.cache, args.results, args.seed, args.epochs, args.device,
             args.force, args.single_view, args.pose_initialization, args.qat_epochs)


if __name__ == "__main__":
    main()
