"""Disk-backed batches shared by all variants."""

import json
from pathlib import Path

import numpy as np
import torch


class FeatureData:
    def __init__(self, cache, dataset):
        root = Path(cache) / dataset
        self.metadata = json.loads((root / "metadata.json").read_text())
        self.pose = np.load(root / "pose.npy", mmap_mode="r", allow_pickle=False)
        self.arc_pose = np.load(root / "arc_pose.npy", mmap_mode="r", allow_pickle=False)
        self.lag = np.load(root / "lag.npy", mmap_mode="r", allow_pickle=False)
        self.clock = np.load(root / "clock_lag.npy", mmap_mode="r", allow_pickle=False)
        self.labels = np.load(root / "labels.npy", allow_pickle=False)
        self.root = root
        self.splits = {
            key: np.asarray(value, dtype=np.int64)
            for key, value in self.metadata["indices"].items()
        }
        self.num_classes = len(self.metadata["labels"])

    def batch(self, indices, device, clock=False, arc_pose=False, dual_pose=False, include_lag=True):
        source = self.clock if clock else self.lag
        poses = self.arc_pose if arc_pose else self.pose
        batch_pose = np.concatenate((self.pose[indices], self.arc_pose[indices]), axis=1) if dual_pose else poses[indices]
        lag = torch.from_numpy(source[indices].astype(np.float32)).to(device) if include_lag else None
        return (lag,
                torch.from_numpy(batch_pose.astype(np.float32)).to(device),
                torch.from_numpy(self.labels[indices]).to(device))

    def groups(self, indices):
        return [self.metadata["records"][i]["group"] for i in indices]

    def robustness_arrays(self):
        tracks = np.load(self.root / "track.npy", mmap_mode="r", allow_pickle=False)
        confidence = np.load(self.root / "confidence.npy", mmap_mode="r", allow_pickle=False)
        return tracks, confidence
