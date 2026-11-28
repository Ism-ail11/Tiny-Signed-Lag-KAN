"""Combine complementary pose encoders in one INT8 Signed-Lag KAN checkpoint."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8
from proposed_model.network import SignedLagKAN

from .data import FeatureData
from .optimize import completed, copy_parameters, read_config
from .training import load_model, pack_results


AUXILIARIES = {
    "viewpoint": ("tiny_viewpoint_refined_int8", "model.int8.npz"),
    "attention": ("tiny_attention_refined_int8", "model.int8.npz"),
    "transformer": ("baseline_pose_transformer", "model.pt"),
    "gru": ("baseline_bidirectional_gru", "model.pt"),
}


def scaled_classifier(encoder, scale):
    output = encoder.output
    if isinstance(output, nn.Sequential):
        output = output[-1]
    with torch.no_grad():
        output.weight.mul_(scale)
        if output.bias is not None:
            output.bias.mul_(scale)


@torch.no_grad()
def merge_lag_weights(model, primary, auxiliary, weights):
    """Embed two independent spline heads using disjoint hidden and rank blocks."""
    a, b = primary.config, auxiliary.config
    shape = model.config
    first_even = (a.first_rank + 1) // 2
    second_even = (b.first_rank + 1) // 2
    even = (shape.first_rank + 1) // 2
    model.first_mix.zero_()
    model.second_mix.zero_()
    model.lag_bias.zero_()
    blocks = (
        (primary, slice(0, a.hidden), slice(0, a.second_rank), slice(0, a.output_rank),
         [*range(first_even), *range(even, even + a.first_rank - first_even)]),
        (auxiliary, slice(a.hidden, None), slice(a.second_rank, None), slice(a.output_rank, None),
         [*range(first_even, first_even + second_even),
          *range(even + a.first_rank - first_even, shape.first_rank)]),
    )
    for (source, hidden, rank, output, basis_indices), weight in zip(blocks, weights):
        pair_indices = [shape.pairs.index(pair) for pair in source.config.pairs]
        model.first_bank[basis_indices] = source.first_bank
        for i, target in enumerate(basis_indices):
            model.first_mix[hidden, :, target][:, pair_indices] = source.first_mix[:, :, i]
        model.hidden_bias[hidden] = source.hidden_bias
        model.second_bank[rank] = source.second_bank
        model.second_mix[output, hidden, rank] = source.second_mix
        model.class_mix[:, output] = weight * source.class_mix
        model.lag_bias.add_(source.lag_bias, alpha=weight)


def combine(primary, auxiliary, first_weight, second_weight):
    """Fold recognition weights into the two pose classifiers and the spline head."""
    first, second = primary.config, auxiliary.config
    shared = ("classes", "pose_dims", "pose_views", "pose_stride")
    if any(getattr(first, name) != getattr(second, name) for name in shared):
        raise ValueError("Both pose encoders must use the same input views and vocabulary.")
    already_combined = any(config.pose_aux_kind or config.pose_extra_branches or config.pose_view_weights
                           for config in (first, second))
    if first.mode != "tiny" or already_combined:
        raise ValueError("Combining pose streams requires a compact KAN and two individual encoders.")
    spec = replace(first, pose_aux_kind=second.pose_kind, pose_aux_width=second.pose_width,
                   pose_aux_rank=second.pose_rank, pose_aux_rich=second.rich_pose)
    if second.mode == "tiny":
        spline_fields = ("lag_bins", "basis", "symmetry", "unsigned")
        if any(getattr(first, name) != getattr(second, name) for name in spline_fields):
            raise ValueError("Both compact models must use the same lag grid and spline symmetry.")
        if first.first_rank % 2 or second.first_rank % 2:
            raise ValueError("Combining symmetric spline banks requires even first-layer ranks.")
        spec = replace(spec, pairs=tuple(sorted(set(first.pairs) | set(second.pairs))),
                       hidden=first.hidden + second.hidden, output_rank=first.output_rank + second.output_rank,
                       first_rank=first.first_rank + second.first_rank, second_rank=first.second_rank + second.second_rank)
    elif second.mode != "pose":
        raise ValueError("The auxiliary branch must be a pose classifier or a compact KAN.")
    model = SignedLagKAN(spec)
    copy_parameters(model, primary)
    model.pose_aux.load_state_dict(auxiliary.pose_encoder.state_dict())
    scaled_classifier(model.pose_encoder, first_weight)
    scaled_classifier(model.pose_aux, second_weight)
    if second.mode == "tiny":
        merge_lag_weights(model, primary, auxiliary, (first_weight, second_weight))
    else:
        with torch.no_grad():
            model.class_mix.mul_(first_weight)
            model.lag_bias.mul_(first_weight)
    return model.eval()


def validation_temperature(directory):
    with np.load(directory / "predictions.npz", allow_pickle=False) as predictions:
        return float(predictions["validation_temperature"])


def fit(dataset, cache, results, seed=17, force=False):
    anchor = results / "runs" / dataset / "seed-17"
    output = results / "runs" / dataset / f"seed-{seed}"
    primary_folder = anchor / "tiny_cnn_initialized_qat_int8"
    primary = load_int8(primary_folder / "model.int8.npz")
    data = FeatureData(cache, dataset)
    config = replace(read_config(primary_folder), validation_only=True)
    base_temperature = validation_temperature(primary_folder)
    for method, (name, artifact) in AUXILIARIES.items():
        folder = anchor / name
        model_path = folder / artifact
        auxiliary = load_int8(model_path) if artifact.endswith(".npz") else load_model(model_path)
        # Temperature scaling only calibrates the relative strength of pose logits.
        ratio = base_temperature / validation_temperature(folder)
        for numerator, denominator in ((1, 3), (1, 2)):
            share = numerator / denominator
            run = output / f"tiny_pose_{method}_{numerator}of{denominator}_int8"
            if not force and completed(run, "model.int8.npz"):
                continue
            model = combine(primary, auxiliary, 1 - share, share * ratio)
            result = pack_results(model, data, config, run, seed, "cpu", int8=True)
            print(f"{run.name}: validation {result['validation']['top1']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    fit(args.dataset, args.cache, args.results, args.seed, args.force)


if __name__ == "__main__":
    main()
