"""Rate, jitter, occlusion, explanation faithfulness and deployment diagnostics."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from datasets_preprocessing.lags import lag_distributions, resample
from datasets_preprocessing.sources import DATASETS
from model_compression.quantization import load_int8
from xai.contrastive import bands, class_margin, explain, sampled_order_attribution, symmetrize

from .data import FeatureData
from .training import load_model, ordered_batches, write_json


def selected_indices(data, cap, seed):
    rng = np.random.default_rng(seed)
    test = data.splits["test"]
    return np.sort(rng.choice(test, size=cap, replace=False)) if len(test) > cap else test


def confidence_interval(values, seed, draw=400):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    boot = values[rng.integers(len(values), size=(draw, len(values)))].mean(1)
    return [float(x) for x in np.quantile(boot, [0.025, 0.975])]


def subset_spacing(length, amount, rng):
    width = min(length, int(round(length * amount)))
    start = int(rng.integers(max(1, length - width + 1)))
    return slice(start, start + width)


def stress_arrays(data, indices, kind, amount, seed, clock=False, arc_pose=False, dual_pose=False):
    tracks, confidences = data.robustness_arrays()
    bins = data.metadata["bins"]
    lags = []
    poses = []
    for idx in indices:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(idx)]))
        track = tracks[idx].astype(np.float32)
        conf = confidences[idx].astype(np.float32)
        pose = (data.arc_pose if arc_pose and not dual_pose else data.pose)[idx].astype(np.float32)
        secondary = data.arc_pose[idx].astype(np.float32) if dual_pose else None
        if kind == "pace" and amount:
            # Monotone smooth reparameterization s + a*s*(1-s), |a|<1.
            direction = rng.choice([-1, 1])
            axis = np.linspace(0, 1, len(track))
            coordinates = axis + direction * amount * axis * (1 - axis)
            track = resample(track, coordinates, len(track))
            conf = resample(conf, coordinates, len(conf))
            if not arc_pose:
                time = np.linspace(0, 1, len(pose))
                pose = resample(pose, time + direction * amount * time * (1 - time), len(pose))
        elif kind == "jitter" and amount:
            track += rng.normal(0, amount, size=track.shape) * conf
            pose += rng.normal(0, amount, size=pose.shape)
            if secondary is not None:
                secondary += rng.normal(0, amount, size=secondary.shape)
        elif kind == "occlusion" and amount:
            side = int(rng.integers(2))
            portion = subset_spacing(len(track), amount, rng)
            conf[portion, side * 10:(side + 1) * 10] = 0
            conf[portion, 20:] = 0
            span = slice(round(portion.start * len(pose) / len(track)),
                         round(portion.stop * len(pose) / len(track)))
            pose[span, 21 + side * 69:21 + (side + 1) * 69] = 0
            pose[span, 159:161] = 0
            if secondary is not None:
                secondary[span, 21 + side * 69:21 + (side + 1) * 69] = 0
                secondary[span, 159:161] = 0
        if secondary is not None:
            pose = np.concatenate((pose, secondary), axis=0)
        lags.append(lag_distributions(track, conf, bins=bins, arc=not clock))
        poses.append(pose)
    return torch.from_numpy(np.stack(lags)), torch.from_numpy(np.stack(poses))


@torch.no_grad()
def logits_batches(model, lag, pose, batch=96):
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(a.to(device), b.to(device)).cpu()
                      for a, b in zip(lag.split(batch), pose.split(batch))])


@torch.no_grad()
def robustness(model, data, indices, seed, clock=False, arc_pose=False):
    levels = {
        "pace": [0.0, 0.2, 0.4, 0.6, 0.8, 0.95],
        "jitter": [0.0, 0.01, 0.025, 0.05, 0.085, 0.12],
        "occlusion": [0.0, 0.10, 0.20, 0.35, 0.5, 0.7],
    }
    reference_lag, reference_pose = stress_arrays(data, indices, "pace", 0, seed, clock, arc_pose, model.config.pose_views == 2)
    reference = logits_batches(model, reference_lag, reference_pose).argmax(1).numpy()
    gold = data.labels[indices]
    results = {}
    for kind, severities in levels.items():
        rows = []
        for severity in severities:
            lag, pose = stress_arrays(data, indices, kind, severity, seed, clock, arc_pose, model.config.pose_views == 2)
            predictions = logits_batches(model, lag, pose).argmax(1).numpy()
            hits = predictions == gold
            outcome = {
                "severity": severity, "top1": float(hits.mean()),
                "ci95": confidence_interval(hits, seed),
                "prediction_agreement": float((predictions == reference).mean()),
                "mean_lag_error": float((lag - reference_lag).abs().mean()),
            }
            rows.append(outcome)
        results[kind] = rows
    return results


@torch.no_grad()
def faithfulness(model, teacher, data, indices, seed, arc_pose=False):
    device = next(model.parameters()).device
    selected = model.config.pairs
    steps = sorted({0, 1, 2, 4, 8, 12, 16, len(selected)})
    rng = np.random.default_rng(seed)
    residuals = []
    directional = []
    spacing = []
    relative = []
    ranked_effect = {k: [] for k in steps}
    random_effect = {k: [] for k in steps}
    activity_effect = {k: [] for k in steps}
    gradient_effect = {k: [] for k in steps}
    comparisons = {count: [] for count in (1, 4, 16, 32)}
    teacher_agreement = []
    teacher_coverage = []
    cases = []
    for subset in ordered_batches(indices, 64):
        lag, pose, truth = data.batch(subset, device, arc_pose=arc_pose,
                                        dual_pose=model.config.pose_views == 2)
        logits, _, static = model(lag, pose, return_parts=True)
        decision = logits.topk(2, dim=-1).indices
        chosen, foil = decision[:, 0], decision[:, 1]
        name_to_result = {
            ref: explain(model, lag, pose, chosen, foil, reference=ref, pose_logits=static)
            for ref in ("order", "spacing", "all")
        }
        order = name_to_result["order"]
        shape = name_to_result["spacing"]
        residuals.extend(
            result.residual.abs().cpu().numpy() for result in name_to_result.values()
        )
        directional.append((order.margin - order.baseline).cpu().numpy())
        spacing.append((shape.margin - shape.baseline).cpu().numpy())
        relative.append((order.margin - class_margin(logits, chosen, foil)).abs().cpu().numpy())
        by_pair = order.contributions.sum(-1)
        priority = by_pair.argsort(dim=-1, descending=True)
        random = torch.as_tensor(np.argsort(rng.random(by_pair.shape), axis=1), device=device)
        selected_lags = model.selected_lags(lag)
        by_activity = selected_lags.sum(-1).argsort(dim=-1, descending=True)
        gradient = None
        for count in comparisons:
            approximation = sampled_order_attribution(model, lag, chosen, foil, steps=count)
            difference = (approximation - order.contributions).abs().sum((1, 2))
            comparisons[count].append(difference.cpu().numpy())
            if count == 1:
                gradient = approximation.sum(-1).argsort(dim=-1, descending=True)
        symmetric = symmetrize(selected_lags)
        baseline = class_margin(logits, chosen, foil)
        static_margin = class_margin(static, chosen, foil)
        for k in steps:
            for ranking, savings in ((priority, ranked_effect), (random, random_effect),
                                     (by_activity, activity_effect), (gradient, gradient_effect)):
                mask = torch.zeros_like(by_pair, dtype=torch.bool)
                mask.scatter_(1, ranking[:, :k], True)
                edit = torch.where(mask[..., None], symmetric, selected_lags)
                edit_scores = model.lag_logits(model.lag_hidden(edit))
                edited = class_margin(edit_scores, chosen, foil) + static_margin
                savings[k].append((baseline - edited).cpu().numpy())
        if teacher is not None:
            _, teacher_pose, _ = data.batch(subset, device, dual_pose=teacher.config.pose_views == 2)
            teacher_explanation = explain(teacher, lag, teacher_pose, chosen, foil, "order")
            teacher_all = teacher_explanation.contributions.sum(-1)
            index = [teacher.config.pairs.index(pair) for pair in selected]
            teacher_subset = teacher_all[:, index]
            teacher_agreement.append(
                (by_pair.argmax(1) == teacher_subset.argmax(1)).cpu().numpy()
            )
            teacher_coverage.append(
                (teacher_subset.abs().sum(1) / teacher_all.abs().sum(1).clamp_min(1e-9)).cpu().numpy()
            )
        for j in (chosen == truth).nonzero(as_tuple=True)[0].tolist():
            value = float(by_pair[j].max())
            if len(cases) == 0 or value > cases[0][0]:
                k = int(by_pair[j].argmax())
                profile = selected_lags[j, k].cpu().numpy()
                contribution = order.contributions[j, k].cpu().numpy()
                curves = model.edge_curves()[:, k]
                best_hidden = int(curves.abs().sum(-1).argmax())
                cases = [(value, {
                    "sample_id": data.metadata["records"][int(subset[j])]["id"],
                    "chosen": data.metadata["labels"][int(chosen[j])],
                    "foil": data.metadata["labels"][int(foil[j])],
                    "order_neutral_margin": float(order.baseline[j]),
                    "observed_margin": float(order.margin[j]),
                    "pair": data.metadata["pairs"][selected[k]],
                    "lag": model.lag_grid.cpu().tolist(),
                    "lag_mass": profile.tolist(),
                    "attribution": contribution.tolist(),
                    "edge_spline": curves[best_hidden].cpu().tolist(),
                    "top_evidence": [
                        {"pair": data.metadata["pairs"][selected[int(p)]],
                         "contribution": float(by_pair[j, p])}
                        for p in priority[j, :4]
                    ],
                })]
    rows = []
    for k in steps:
        first = np.concatenate(ranked_effect[k])
        second = np.concatenate(random_effect[k])
        activity = np.concatenate(activity_effect[k])
        gradient = np.concatenate(gradient_effect[k])
        rows.append({
            "pairs": k, "ranked": float(first.mean()), "random": float(second.mean()),
            "ranked_ci95": confidence_interval(first, seed),
            "random_ci95": confidence_interval(second, seed),
            "ranked_minus_random": float((first - second).mean()),
            "activity": float(activity.mean()), "gradient": float(gradient.mean()),
        })
    return {
        "n": len(indices),
        "max_completeness_residual": float(np.concatenate(residuals).max()),
        "max_forward_margin_error": float(np.concatenate(relative).max()),
        "mean_absolute_order_effect": float(np.abs(np.concatenate(directional)).mean()),
        "mean_absolute_spacing_effect": float(np.abs(np.concatenate(spacing)).mean()),
        "teacher_top_pair_agreement_on_retained": (
            float(np.concatenate(teacher_agreement).mean()) if teacher_agreement else None
        ),
        "teacher_absolute_order_mass_retained": (
            float(np.concatenate(teacher_coverage).mean()) if teacher_coverage else None
        ),
        "neutralization": rows,
        "mean_l1_numerical_attribution_error": {
            str(count): float(np.concatenate(errors).mean()) for count, errors in comparisons.items()
        },
        "example": cases[0][1] if cases else None,
    }


@torch.no_grad()
def efficiency(model, data, device, trials=125):
    index = data.splits["test"][:1]
    lag, pose, _ = data.batch(index, device, dual_pose=model.config.pose_views == 2)
    for _ in range(20):
        model(lag, pose)

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times = []
    explanation = []
    for _ in range(trials):
        before = time.perf_counter_ns()
        logits, _, static = model(lag, pose, return_parts=True)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - before) / 1e6)
        if model.config.mode in ("dense", "tiny"):
            choices = logits.topk(2).indices
            before = time.perf_counter_ns()
            explain(model, lag, pose, choices[:, 0], choices[:, 1], pose_logits=static)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            explanation.append((time.perf_counter_ns() - before) / 1e6)
    parameter_bytes = sum(param.numel() * param.element_size() for param in model.parameters())
    return {
        "device": str(device), "threads": torch.get_num_threads(), "trials": trials,
        "runtime_parameter_bytes": parameter_bytes,
        "forward_p50_ms": float(np.median(times)),
        "forward_p95_ms": float(np.quantile(times, 0.95)),
        "explain_p50_ms": float(np.median(explanation)) if explanation else None,
        "explain_p95_ms": float(np.quantile(explanation, 0.95)) if explanation else None,
        "process_peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }


def run_diagnostics(dataset, cache, results, seed, cap, device):
    data = FeatureData(cache, dataset)
    home = results / "runs" / dataset / f"seed-{seed}"
    output = results / "diagnostics" / dataset / f"seed-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    deployment = results / "deployment" / dataset
    selected = deployment if (deployment / "model.int8.npz").exists() else home / "tiny_int8"
    model = load_int8(selected / "model.int8.npz", device)
    teacher = load_model(home / "dense" / "model.pt", device)
    configuration = json.loads((selected / "metrics.json").read_text())["training"]
    indices = selected_indices(data, cap, seed)
    summary = {
        "dataset": dataset, "seed": seed, "n": len(indices),
        "deployment": str(selected.relative_to(results)),
        "footprint": efficiency(model, data, device),
        "xai": faithfulness(model, teacher, data, indices, seed, configuration["arc_pose"]),
        "robustness": robustness(model, data, indices, seed, arc_pose=configuration["arc_pose"]),
    }
    clock = home / "clock_time" / "model.pt"
    if clock.exists():
        base = load_model(clock, device)
        summary["clock_control_robustness"] = robustness(base, data, indices, seed, clock=True)
    write_json(output / "diagnostics.json", summary)
    print(f"{dataset}: robustness and explanation diagnostics on {len(indices)} clips", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cap", type=int, default=640)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run_diagnostics(args.dataset, args.cache, args.results, args.seed, args.cap, args.device)


if __name__ == "__main__":
    main()
