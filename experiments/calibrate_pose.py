"""Fuse complementary pose encoders with regularized, validation-only view weights."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8, quantize_tensor
from proposed_model.network import PoseBranchConfig, SignedLagKAN

from .adapt_pose import COMPACT_ANCHOR, TEACHER_ANCHORS
from .data import FeatureData
from .metrics import compute, temperature
from .optimize import copy_parameters
from .training import TrainingConfig, load_model, ordered_batches, pack_results, write_json


POSE_CHECKPOINTS = {
    "cnn": (COMPACT_ANCHOR, "model.int8.npz"),
    "paired_cnn": ("tiny_paired_temporal_int8", "model.int8.npz"),
    "paired_transformer": ("tiny_paired_transformer_int8", "model.int8.npz"),
    "paired_graph": ("tiny_paired_graph_int8", "model.int8.npz"),
    "viewpoint": ("tiny_viewpoint_refined_int8", "model.int8.npz"),
    "attention": ("tiny_attention_refined_int8", "model.int8.npz"),
    "gru": ("baseline_bidirectional_gru", "model.pt"),
    "graph": ("baseline_hand_stgcn", "model.pt"),
    "transformer": ("baseline_pose_transformer", "model.pt"),
    "mixer": ("baseline_temporal_mixer", "model.pt"),
}

# Compare a small set of complementary receptive fields on the same validation folds.
RECIPES = {
    "recurrent_graph": ("paired_cnn", "gru", "graph"),
    "attention_graph": ("paired_cnn", "paired_transformer", "graph"),
    "cross_context": ("paired_cnn", "viewpoint", "paired_transformer"),
    "conv_transformer": ("paired_cnn", "paired_transformer"),
    "recurrent_transformer": ("paired_cnn", "gru", "paired_transformer"),
    "pose_mixer": ("paired_cnn", "mixer", "paired_transformer"),
    "shared_attention": ("cnn", "attention", "transformer"),
    "temporal_robust": ("cnn", "paired_cnn", "viewpoint"),
    "light_view": ("paired_cnn", "viewpoint"),
    "graph_transformer": ("cnn", "graph", "transformer"),
    "adapted_graph_recurrent": ("paired_cnn", "paired_graph", "gru"),
    "adapted_graph_attention": ("paired_cnn", "paired_graph", "paired_transformer"),
}
GRAPH_EXTENSION = ("paired_cnn", "gru", "paired_transformer", "paired_graph")


def branch_config(model):
    c = model.config
    return PoseBranchConfig(c.pose_kind, c.pose_width, c.pose_rank, c.rich_pose, c.pose_stride)


@torch.no_grad()
def quantized_pose(encoder):
    for value in encoder.state_dict().values():
        if value.is_floating_point() and value.ndim >= 2:
            packed, scale = quantize_tensor(value)
            value.copy_(packed.float() * scale)


def read_sources(anchor):
    models = {}
    for source, (folder, name) in POSE_CHECKPOINTS.items():
        file = anchor / folder / name
        models[source] = load_int8(file) if file.suffix == ".npz" else load_model(file)
        if file.suffix != ".npz":
            quantized_pose(models[source].pose_encoder)
    return models


@torch.no_grad()
def validation_inputs(data, sources, lag_models):
    pose_outputs = {key: [] for key in sources}
    lag_outputs = {key: [] for key in lag_models}
    complete_outputs = {key: [] for key in lag_models}
    labels = []
    for indices in ordered_batches(data.splits["val"], 64):
        lag, pose, batch_labels = data.batch(indices, "cpu", dual_pose=True)
        batch, frames, dims = pose.shape
        flat_views = pose.reshape(batch * 2, frames // 2, dims)
        for key, model in sources.items():
            stride = model.config.pose_stride
            sampled = (F.avg_pool1d(flat_views.transpose(1, 2), stride, ceil_mode=True).transpose(1, 2)
                       if stride > 1 else flat_views)
            pose_outputs[key].append(model.pose_encoder(sampled).reshape(batch, 2, -1).numpy())
        for key, model in lag_models.items():
            lag_part = model.lag_logits(model.lag_hidden(model.selected_lags(lag))).numpy()
            static = (pose_outputs[key][-1].mean(1) if key in sources
                      else model.pose_logits(pose).numpy())
            lag_outputs[key].append(lag_part)
            complete_outputs[key].append(lag_part + static)
        labels.append(batch_labels.numpy())
    poses, lags, totals = ({key: np.concatenate(chunks) for key, chunks in outputs.items()}
                          for outputs in (pose_outputs, lag_outputs, complete_outputs))
    return poses, lags, totals, np.concatenate(labels)


def fit_mix(lag, total, pose, labels):
    """Learn global nonnegative weights. Temperatures and weights use the same fold."""
    scales = np.asarray([temperature(total, labels),
                         *(temperature(item.mean(1), labels) for item in pose)])
    features = [lag / scales[0]]
    for value, scale in zip(pose, scales[1:]):
        features.extend((value[:, 0] / scale, value[:, 1] / scale))
    features = np.asarray(features, dtype=np.float64)
    # Removing sample-specific offsets leaves logits, margins, and probabilities equivalent.
    features -= features.mean(2, keepdims=True)
    prior = np.r_[0.85, np.full(2 * len(pose), 1 / (2 * len(pose)))]
    sample = np.arange(len(labels))

    def objective(weights):
        score = np.einsum("f,fnc->nc", weights, features)
        normalizer = logsumexp(score, axis=1, keepdims=True)
        error = np.exp(score - normalizer)
        error[sample, labels] -= 1
        displacement = weights - prior
        imbalance = displacement[1::2] - displacement[2::2]
        loss = ((normalizer[:, 0] - score[sample, labels]).mean()
                + 0.025 * (displacement @ displacement) + 0.035 * (imbalance @ imbalance))
        gradient = np.einsum("nc,fnc->f", error, features) / len(labels) + 0.05 * displacement
        gradient[1::2] += 0.07 * imbalance
        gradient[2::2] -= 0.07 * imbalance
        return loss, gradient

    result = minimize(objective, prior, method="L-BFGS-B", jac=True,
                      bounds=[(0.35, 1.45), *[(0.025, 1.2)] * (len(prior) - 1)],
                      options={"maxiter": 200, "ftol": 1e-11})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Pose calibration did not converge: {result.message}")
    return float(result.x[0] / scales[0]), result.x[1:].reshape(-1, 2) / scales[1:, None]


def mix_scores(lag, pose, lag_scale, view_weights):
    return lag_scale * lag + sum((weights[None, :, None] * scores).sum(1)
                                 for scores, weights in zip(pose, view_weights))


def cross_validate_mix(lag, total, pose, labels, splits):
    output = np.empty_like(lag)
    for train_rows, check_rows in splits:
        lag_scale, weights = fit_mix(lag[train_rows], total[train_rows],
                                     [value[train_rows] for value in pose], labels[train_rows])
        output[check_rows] = mix_scores(lag[check_rows], [value[check_rows] for value in pose],
                                        lag_scale, weights)
    return compute(output, labels)


@torch.no_grad()
def assemble(lag_model, pose_models, lag_scale, view_weights):
    first, *other = [branch_config(model) for model in pose_models]
    second = other[0]
    spec = replace(lag_model.config, pose_kind=first.kind, pose_width=first.width, pose_rank=first.rank,
                   rich_pose=first.rich, pose_stride=first.stride,
                   pose_aux_kind=second.kind, pose_aux_width=second.width, pose_aux_rank=second.rank,
                   pose_aux_rich=second.rich, pose_aux_stride=second.stride,
                   pose_extra_branches=tuple(other[1:]), pose_view_weights=tuple(map(tuple, view_weights.tolist())))
    model = SignedLagKAN(spec)
    copy_parameters(model, lag_model, lambda name: not name.startswith("pose_"))
    for encoder, source in zip(model.pose_branches(), pose_models):
        encoder.load_state_dict(source.pose_encoder.state_dict())
    model.class_mix.mul_(lag_scale)
    model.lag_bias.mul_(lag_scale)
    return model.eval()


def calibrate(dataset, cache, results, seed=17, graph_extension=False):
    folder = results / "runs" / dataset / f"seed-{seed}"
    anchor = results / "runs" / dataset / "seed-17"
    data = FeatureData(cache, dataset)
    sources = read_sources(anchor)
    lag_models = {name: sources[name] for name in ("cnn", "paired_cnn")}
    incumbent = anchor / TEACHER_ANCHORS[dataset] / "model.int8.npz"
    lag_models["incumbent"] = load_int8(incumbent)
    poses, lags, totals, labels = validation_inputs(data, sources, lag_models)
    splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(labels, labels))
    recipes = dict(RECIPES)
    if graph_extension:
        recipes["graph_extension"] = GRAPH_EXTENSION
    comparisons = []
    for lag_name, recipe in product(lag_models, recipes):
        member_keys = recipes[recipe]
        scores = cross_validate_mix(lags[lag_name], totals[lag_name],
                                    [poses[key] for key in member_keys], labels, splits)
        comparisons.append({"lag": lag_name, "name": recipe, "pose": member_keys, "cross_validation": scores})
    comparisons.sort(key=lambda row: (-row["cross_validation"]["top1"], row["cross_validation"]["nll"]))
    # Compare the two compact lag heads and the previously deployed lag head as two cohorts.
    compact = [row for row in comparisons if row["name"] != "graph_extension"]
    finalists = ([row for row in compact if row["lag"] != "incumbent"][:3]
                 + [row for row in compact if row["lag"] == "incumbent"][:3])
    if graph_extension:
        finalists.append(next(row for row in comparisons if row["name"] == "graph_extension"))
    config = TrainingConfig(validation_only=True)
    for choice in finalists:
        lag_name = choice["lag"]
        members = choice["pose"]
        lag_scale, weights = fit_mix(lags[lag_name], totals[lag_name], [poses[key] for key in members], labels)
        model = assemble(lag_models[lag_name], [sources[key] for key in members], lag_scale, weights)
        output = folder / f"tiny_view_mix_{lag_name}_{choice['name']}_int8"
        result = pack_results(model, data, config, output, seed, "cpu", int8=True)
        choice.update(run=str(output.relative_to(results)), validation=result["validation"],
                      lag_scale=lag_scale, view_weights=weights.tolist())
        print(f"{dataset} {output.name}: OOF {choice['cross_validation']['top1']:.4f}, "
              f"INT8 validation {result['validation']['top1']:.4f}, "
              f"{result['checkpoint_bytes'] / 1024:.1f} KiB", flush=True)
    write_json(folder / "pose_calibration.json", {
        "procedure": "Three stratified validation folds, regularized positive mixing, full-validation refit.",
        "incumbent_lag_checkpoint": str(incumbent.relative_to(results)),
        "sources": {key: str((anchor / folder / name).relative_to(results))
                    for key, (folder, name) in POSE_CHECKPOINTS.items()},
        "candidates": comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--graph-extension", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for dataset in args.datasets:
        calibrate(dataset, args.cache, args.results, args.seed, args.graph_extension)


if __name__ == "__main__":
    main()
