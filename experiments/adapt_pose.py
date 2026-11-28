"""Fine-tune Tiny Signed-Lag KAN on paired time and motion-progress views."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .optimize import completed, copy_parameters, export_trial, read_config
from .refine import refinement_targets
from .training import TrainingConfig, load_model, train


COMPACT_ANCHOR = "tiny_cnn_initialized_qat_int8"
TEACHER_ANCHORS = {
    "lsa64": "tiny_pose_gru_1of2_int8",
    "libras_ufop": "tiny_pose_viewpoint_1of3_int8",
}
DONORS = {"transformer": "baseline_pose_transformer", "graph": "baseline_hand_stgcn"}


def adapt(dataset, backbone, cache, results, seed=17, epochs=16, force=False):
    anchor = results / "runs" / dataset / "seed-17"
    name = f"tiny_paired_{backbone}"
    trial = results / "runs" / dataset / f"seed-{seed}" / name
    exported = trial.with_name(f"{name}_int8")
    if not force and completed(exported, "model.int8.npz"):
        return

    data = FeatureData(cache, dataset)
    if not force and completed(trial, "model.pt"):
        model, config = load_model(trial / "model.pt"), read_config(trial)
    else:
        base = load_int8(anchor / COMPACT_ANCHOR / "model.int8.npz")
        donor = load_model(anchor / DONORS[backbone] / "model.pt") if backbone in DONORS else base
        reference = load_int8(anchor / TEACHER_ANCHORS[dataset] / "model.int8.npz")
        spec = replace(base.config, pose_kind=donor.config.pose_kind,
                       pose_width=donor.config.pose_width, pose_rank=donor.config.pose_rank,
                       pose_stride=donor.config.pose_stride, rich_pose=donor.config.rich_pose)
        config = TrainingConfig(
            epochs=epochs, batch=64, lr=0.00065 if backbone == "temporal" else 0.0008,
            patience=9, weight_decay=0.008, alpha=0.38, attribution=5.0,
            temperature=2.2, label_smoothing=0.025, noise=0.03, aux_lag=0.04,
            blend=0.08, kinematic_augment=True, ema_decay=0.97,
            viewpoint_noise=0.08 if dataset == "lsa64" else 0.11,
            validation_only=True, view_consistency=0.16,
        )
        torch.manual_seed(seed)
        model = SignedLagKAN(spec)
        copy_parameters(model, base, lambda name: not name.startswith("pose_encoder."))
        model.pose_encoder.load_state_dict(donor.pose_encoder.state_dict())
        targets = refinement_targets(reference, anchor, data, config, "cpu")
        model = train(model, data, config, trial, seed, teacher=reference, targets=targets)

    export_trial(model, data, config, trial, exported, seed, "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--backbone", choices=("temporal", *DONORS), required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    adapt(args.dataset, args.backbone, args.cache, args.results, args.seed, args.epochs, args.force)


if __name__ == "__main__":
    main()
