"""Recognize an isolated sign and export its frame-linked decision evidence."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from datasets_preprocessing.geometry import FACE_DIMENSIONS, PAIR_DEFINITIONS, POSE_DIMENSIONS, features, pair_labels
from datasets_preprocessing.lags import event_profiles, preprocess_sequence, smooth_geometry
from datasets_preprocessing.video import extract_video, load_landmark_npz
from experiments.training import load_model, write_json
from model_compression.quantization import load_int8
from xai.contrastive import bands, explain


@torch.no_grad()
def infer(model, raw, labels, timestamps, *, arc_pose=False, foil=None, limit=6, frames=32):
    started = time.perf_counter()
    include_face = model.config.pose_dims == POSE_DIMENSIONS + FACE_DIMENSIONS
    geometry = features(raw, include_face=include_face)
    bins = (model.config.lag_bins + 1) // 2
    pose, progress_pose, lag, _, _, _ = preprocess_sequence(geometry, frames=frames, bins=bins)
    t_lag = torch.from_numpy(lag[None])
    pose_input = (np.concatenate((pose, progress_pose), axis=0) if model.config.pose_views == 2
                  else progress_pose if arc_pose else pose)
    t_pose = torch.from_numpy(pose_input[None])
    prepared = time.perf_counter()
    logits, _, static = model(t_lag, t_pose, return_parts=True)
    ranked = logits[0].argsort(descending=True)
    probabilities = logits.softmax(-1)[0]
    top = int(ranked[0])
    foil_idx = int(ranked[1]) if foil is None else labels.index(foil)
    if foil_idx == top:
        raise ValueError("The rival gloss must be different from the prediction.")
    chosen = torch.tensor([top])
    rival = torch.tensor([foil_idx])
    scored = time.perf_counter()
    result = explain(model, t_lag, t_pose, chosen, rival, "order", pose_logits=static)
    spacing = explain(model, t_lag, t_pose, chosen, rival, "spacing", pose_logits=static)
    per_pair = result.contributions[0].sum(-1)
    _, track, visibility = smooth_geometry(geometry)
    time_profiles, arc = event_profiles(track, visibility, bins=bins)
    progress_bins = (np.arange(bins) + 0.5) / bins
    converted = np.interp(progress_bins, arc, timestamps)
    evidence = []
    names = pair_labels()
    for index in per_pair.abs().argsort(descending=True)[:limit].tolist():
        source = model.config.pairs[index]
        i, di, j, dj = PAIR_DEFINITIONS[source]
        by_band = bands(result.contributions[0, index], model.lag_grid).tolist()
        dominant_bin = int(result.contributions[0, index].abs().argmax())
        shift = dominant_bin - bins + 1
        first, second = time_profiles[i, int(di < 0)], time_profiles[j, int(dj < 0)]
        valid = np.arange(max(0, -shift), min(bins, bins - shift))
        products = first[valid] * second[valid + shift]
        segment = None
        if len(valid) and products.max() > 0 and abs(by_band[0]) + abs(by_band[1]) + abs(by_band[2]) > 0:
            earlier = valid[products.argmax()]
            later = earlier + shift
            segment = [float(converted[earlier]), float(converted[later])]
        evidence.append({
            "pair": names[source],
            "signed_margin_contribution": float(per_pair[index]),
            "negative_near_zero_positive": by_band,
            "approximate_event_times": segment,
            "lag_axis": model.lag_grid.tolist(),
            "signed_lag_contributions": result.contributions[0, index].tolist(),
        })
    finished = time.perf_counter()
    return {
        "prediction": labels[top], "rival": labels[foil_idx],
        "top5": [{"gloss": labels[int(i)], "uncalibrated_probability": float(probabilities[i])}
                 for i in ranked[:5]],
        "observed_margin": float(result.margin[0]),
        "order_neutral_margin": float(result.baseline[0]),
        "empty_event_margin": float(spacing.baseline[0]),
        "order_margin_change": float(result.margin[0] - result.baseline[0]),
        "spacing_margin_change": float(spacing.margin[0] - spacing.baseline[0]),
        "completeness_residual": float(result.residual[0]),
        "evidence": evidence,
        "timing_ms": {
            "preprocess": (prepared - started) * 1000, "forward": (scored - prepared) * 1000,
            "explanation_and_event_mapping": (finished - scored) * 1000,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", type=Path)
    group.add_argument("--landmarks", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="Dataset coverage JSON or label list.")
    parser.add_argument("--output", type=Path, default=Path("prediction.json"))
    parser.add_argument("--foil")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--pose-progress", action="store_true")
    parser.add_argument("--hand-only", action="store_true", help="Match LSA64 preprocessing.")
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_int8(args.model) if args.model.suffix == ".npz" else load_model(args.model)
    label_info = json.loads(args.labels.read_text())
    labels = label_info["labels"] if isinstance(label_info, dict) else label_info
    if len(labels) != model.config.classes:
        parser.error("The label file must match the model vocabulary.")
    if args.video:
        raw, timestamps, elapsed = extract_video(args.video, args.stride, include_pose=not args.hand_only)
    else:
        raw = load_landmark_npz(args.landmarks, include_pose=not args.hand_only)
        timestamps = np.linspace(0, 1, len(raw.left))
        elapsed = None
    result = infer(model, raw, labels, timestamps, arc_pose=args.pose_progress,
                   foil=args.foil, frames=args.frames)
    result["event_time_unit"] = "seconds" if args.video else "fraction of input track"
    if elapsed is not None:
        result["timing_ms"]["video_and_landmark_extraction"] = elapsed * 1000
        result["timing_ms"]["complete_pipeline"] = sum(result["timing_ms"].values())
        result["decoded_landmark_frames"] = len(timestamps)
    write_json(args.output, result)
    print(f"{result['prediction']} vs {result['rival']} · margin {result['observed_margin']:+.3f}")


if __name__ == "__main__":
    main()
