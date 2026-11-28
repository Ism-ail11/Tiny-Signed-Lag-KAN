"""Train and evaluate reproducible model variants on the public corpora."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from datasets_preprocessing.sources import DATASETS
from model_compression.pruning import rank_pairs
from proposed_model.network import ModelConfig, SignedLagKAN

from .data import FeatureData
from .training import TrainingConfig, load_model, pack_results, train, write_json


SETTINGS = {
    "lsa64": dict(epochs=54, batch=96, dense=(56, 72, 80), compact=(16, 32, 32, 16),
                  refine=(24, 48, 48, 24), noise=0.031, dropout=0.17, blend=0.13),
    "libras_ufop": dict(epochs=72, batch=64, dense=(64, 80, 96), compact=(16, 40, 40, 20),
                       refine=(24, 64, 64, 28), noise=0.040, dropout=0.21, blend=0.16),
}


def run_dataset(dataset, cache, results, seed, suite="all", device="cpu",
                epoch_cap=None, force=False):
    data = FeatureData(cache, dataset)
    path = Path(results) / "runs" / dataset / f"seed-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    settings = SETTINGS[dataset]
    cap = epoch_cap if epoch_cap is not None else settings["epochs"]
    primary_epochs = min(settings["epochs"], cap)
    train_config = TrainingConfig(
        epochs=primary_epochs, batch=settings["batch"], noise=settings["noise"],
        patience=max(11, primary_epochs // 3), blend=settings["blend"],
        lr=0.0029, kinematic_augment=dataset == "libras_ufop",
        ema_decay=0.95 if dataset == "libras_ufop" else 0.0,
    )
    pair_indices = tuple(range(data.lag.shape[1]))
    dense_hidden, dense_pose, dense_rank = settings["dense"]
    dense_spec = ModelConfig(
        classes=data.num_classes, pose_dims=data.pose.shape[-1], lag_bins=data.lag.shape[-1],
        pairs=pair_indices, hidden=dense_hidden, pose_width=dense_pose, pose_rank=dense_rank,
        dropout=settings["dropout"], mode="dense",
    )

    def fit(name, spec, cfg, teacher=None, initial=None):
        folder = path / name
        if not force and (folder / "metrics.json").exists() and (folder / "model.pt").exists():
            return load_model(folder / "model.pt", device)
        torch.manual_seed(seed)
        model = SignedLagKAN(spec)
        return train(model, data, cfg, folder, seed, device, teacher=teacher, initial=initial)

    teacher = fit("dense", dense_spec, train_config)
    if suite == "teacher":
        return
    pruning = path / "pair_ranking.json"
    if pruning.exists() and not force:
        chosen = json.loads(pruning.read_text())["ranked_indices"]
    else:
        chosen, relevance = rank_pairs(teacher, data, device, seed)
        write_json(pruning, {"ranked_indices": chosen, "scores_in_input_order": relevance.tolist()})

    h, width, pose_rank, rank = settings["compact"]
    compact_spec = replace(
        dense_spec, hidden=h, pose_width=width, pose_rank=pose_rank, output_rank=rank,
        mode="tiny", pairs=tuple(sorted(chosen[:24])), rich_pose=False,
    )
    distilled = replace(train_config, alpha=0.52, aux_lag=0.10)
    xai_config = replace(distilled, attribution=8.0)
    scored = {}
    if suite == "candidate":
        h, width, pose_rank, rank = settings["refine"]
        architecture = replace(
            compact_spec, hidden=h, pose_kind="articulated", pose_width=64, pose_rank=64,
            output_rank=rank,
            pairs=tuple(sorted(chosen[:32])), dropout=0.19,
        )
        strength = replace(
            xai_config, epochs=cap, noise=0.034, lr=0.0035, patience=max(10, cap // 3),
            blend=0.10, label_smoothing=0.035,
        )
        fit("tiny_articulated", architecture, strength, teacher=teacher)
        return

    if suite in ("primary", "all", "refine", "improve", "strengthen"):
        fit("tiny_logits", compact_spec, distilled, teacher=teacher)
        attributed = fit("tiny_xai", compact_spec, xai_config, teacher=teacher)
        scored["tiny_xai"] = (attributed, xai_config)
    if suite in ("primary", "all", "refine", "improve", "strengthen"):
        h, width, pose_rank, rank = settings["refine"]
        improved = replace(
            compact_spec, hidden=h, pose_width=width, pose_rank=pose_rank,
            output_rank=rank, pairs=tuple(sorted(chosen[:32])), rich_pose=True,
        )
        improved_config = replace(
            xai_config, noise=xai_config.noise * 1.13, lr=train_config.lr * 0.9,
            attribution=8.0, blend=settings["blend"] + 0.06,
        )
        scored["tiny_refined"] = (
            fit("tiny_refined", improved, improved_config, teacher=teacher), improved_config,
        )
        if suite == "improve":
            phase_config = replace(improved_config, arc_pose=True, noise=0.036, blend=0.06)
            scored["tiny_phase"] = (
                fit("tiny_phase", improved, phase_config, teacher=teacher), phase_config,
            )
            robust_spec = replace(improved, pose_width=56, pose_rank=64, dropout=0.26)
            robust_config = replace(improved_config, noise=0.053, blend=0.35,
                                    weight_decay=0.022)
            scored["tiny_robust"] = (
                fit("tiny_robust", robust_spec, robust_config, teacher=teacher), robust_config,
            )
        if suite == "strengthen":
            architecture = replace(improved, pose_kind="articulated", pose_width=64,
                                   pose_rank=64,
                                   first_rank=4, dropout=0.19)
            strength = replace(
                xai_config, epochs=cap, noise=0.034, attribution=8.0, lr=0.0035,
                patience=max(10, cap // 3), blend=0.1, label_smoothing=0.035,
            )
            scored["tiny_articulated"] = (
                fit("tiny_articulated", architecture, strength, teacher=teacher), strength,
            )
        for candidate in ("tiny_phase", "tiny_robust", "tiny_articulated"):
            if candidate not in scored and (path / candidate / "metrics.json").exists():
                prior = json.loads((path / candidate / "metrics.json").read_text())
                scored[candidate] = (load_model(path / candidate / "model.pt", device),
                                     TrainingConfig(**prior["training"]))
        chosen_variant = max(
            scored,
            key=lambda name: (
                json.loads((path / name / "metrics.json").read_text())["validation"]["top1"],
                -json.loads((path / name / "metrics.json").read_text())["validation"]["nll"],
            ),
        )
        best, cfg = scored[chosen_variant]
        destination = path / "tiny_int8"
        selection_path = path / "selection.json"
        existing = json.loads(selection_path.read_text()) if selection_path.exists() else {}
        change = existing.get("fp32_variant") not in (None, chosen_variant)
        if change and destination.exists():
            snapshot = path / f"int8_from_{existing['fp32_variant']}"
            if not snapshot.exists():
                destination.rename(snapshot)
            else:
                (destination / "model.int8.npz").unlink(missing_ok=True)
        if force or change or not (destination / "metrics.json").exists():
            qcfg = replace(
                cfg, epochs=max(3, min(7, cap // 5)), patience=8, lr=cfg.lr * 0.19, qat=True,
                noise=cfg.noise * 0.6, blend=0.0, ema_decay=0.0,
            )
            qat = fit("tiny_qat_" + chosen_variant, best.config, qcfg, teacher=teacher, initial=best)
            if force:
                (destination / "model.int8.npz").unlink(missing_ok=True)
            pack_results(qat, data, qcfg, destination, seed, device, int8=True)
            write_json(path / "selection.json", {
                "fp32_variant": chosen_variant,
                "selection": "Maximum validation top-1, ties resolved by validation NLL.",
                "quantization": "Weight-only INT8 with per-output scales and FP32 accumulation.",
            })

    if suite == "kd-control":
        size = min(primary_epochs, 48)
        control = replace(distilled, epochs=size, patience=max(10, size // 3))
        fit("tiny_kd_control", compact_spec, control, teacher=teacher)
        return

    if suite in ("all", "ablations"):
        k = min(primary_epochs, 48)
        ablation = replace(train_config, epochs=k, patience=max(10, k // 3))
        kd = replace(ablation, alpha=distilled.alpha, aux_lag=distilled.aux_lag)
        fit("tiny_control", compact_spec, replace(kd, attribution=xai_config.attribution), teacher=teacher)
        fit("tiny_kd_control", compact_spec, kd, teacher=teacher)
        fit("tiny_supervised", compact_spec, ablation)
        fit("pose_only", replace(compact_spec, mode="pose"), ablation)
        fit("lag_only", replace(compact_spec, pose_width=0), ablation)
        fit("unsigned", replace(compact_spec, unsigned=True), kd, teacher=teacher)
        fit("clock_time", compact_spec, replace(kd, clock=True), teacher=teacher)
        fit("lag_mlp", replace(compact_spec, mode="mlp"), kd, teacher=teacher)
        fit("unconstrained_splines", replace(compact_spec, symmetry=False),
            replace(kd, attribution=xai_config.attribution), teacher=teacher)
        fit("unpruned_tiny", replace(compact_spec, pairs=pair_indices),
            replace(kd, attribution=xai_config.attribution), teacher=teacher)
        # Same architecture and training budget with pair selection driven by energy.
        energy = data.lag[data.splits["train"][:min(len(data.splits["train"]), 3000)]].astype("float32")
        energy = energy.sum(-1).mean(0)
        spectral_pairs = tuple(sorted(energy.argsort()[-24:].tolist()))
        fit("energy_pruning", replace(compact_spec, pairs=spectral_pairs),
            replace(kd, attribution=xai_config.attribution), teacher=teacher)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, help="Cap epochs of each fit.")
    parser.add_argument("--suite", choices=("all", "primary", "teacher", "refine", "ablations", "improve", "strengthen", "candidate", "kd-control"),
                        default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run_dataset(args.dataset, args.cache, args.results, args.seed, args.suite, args.device,
                args.epochs, args.force)


if __name__ == "__main__":
    main()
