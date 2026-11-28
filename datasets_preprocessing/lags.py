"""Motion progress and weighted distributions of signed event lags."""

import numpy as np
from scipy.ndimage import median_filter

from .geometry import PAIR_DEFINITIONS


# Normalize the relative influence of position, shape and palm-normal motion.
MOTION_WEIGHTS = np.array([1, 1, .35, .6, .6, .55, .32, .32, .32, .45] * 2 + [.45, .25])
PAIRS = np.asarray(PAIR_DEFINITIONS, dtype=np.int64)


def progress(track, confidence=None):
    differences = np.diff(track, axis=0)
    if confidence is not None:
        visible = np.maximum(confidence[1:], confidence[:-1])
        differences = differences * visible
    increments = np.linalg.norm(differences * MOTION_WEIGHTS, axis=1)
    path = np.r_[0.0, np.cumsum(increments)]
    if path[-1] > 1e-8:
        return path / path[-1]
    return np.linspace(0, 1, len(track))


def resample(values, source, length):
    source = np.asarray(source)
    if len(values) == 1:
        return np.repeat(values, length, axis=0).astype(np.float32)
    keep = np.r_[np.diff(source) > 1e-10, True]
    source = source[keep]
    target = np.linspace(0, 1, length)
    return np.column_stack([
        np.interp(target, source, column)
        for column in values[keep].T
    ]).astype(np.float32)


def event_profiles(track, confidence, bins, arc=True):
    axis = progress(track, confidence) if arc else np.linspace(0.0, 1.0, len(track))
    sampled = resample(track, axis, bins + 1)
    reliability = resample(confidence, axis, bins + 1)
    increments = np.diff(sampled, axis=0)
    increments *= np.minimum(reliability[:-1], reliability[1:])
    positive = np.maximum(increments, 0.0)
    negative = np.maximum(-increments, 0.0)
    event_mass = np.stack((positive.T, negative.T), axis=1)
    totals = event_mass.sum(-1, keepdims=True)
    profile = event_mass / np.maximum(totals, 1e-8)
    # Preserve low-motion/missing information without over-amplifying jitter.
    support = 1.0 - np.exp(-totals / 0.18)
    return (profile * support).astype(np.float32), axis.astype(np.float32)


def lag_distributions(track, confidence, bins=24, arc=True, pair_indices=None, return_axis=False):
    profiles, axis = event_profiles(track, confidence, bins=bins, arc=arc)
    pairs = PAIRS if pair_indices is None else PAIRS[np.asarray(pair_indices)]
    first = profiles[pairs[:, 0], (pairs[:, 1] < 0).astype(int)]
    second = profiles[pairs[:, 2], (pairs[:, 3] < 0).astype(int)]
    # Cross-correlation at positive offset k pairs first[t] with second[t+k].
    size = 2 * bins - 1
    spectrum = np.fft.rfft(first, n=size, axis=-1).conj() * np.fft.rfft(second, n=size, axis=-1)
    lag = np.fft.irfft(spectrum, n=size, axis=-1)
    lag = np.maximum(np.concatenate((lag[:, bins:], lag[:, :bins]), axis=-1), 0)
    lag = lag.astype(np.float32)
    return (lag, axis) if return_axis else lag


def smooth_geometry(geometry):
    pose, track, confidence = geometry
    if len(track) > 5:
        # A 3-frame median removes isolated detector jumps before reparameterizing.
        track = median_filter(track, size=(3, 1), mode="nearest")
        pose = median_filter(pose, size=(3, 1), mode="nearest")
    return pose, track, confidence


def preprocess_sequence(geometry, frames=32, bins=24):
    pose, track, confidence = smooth_geometry(geometry)
    time = np.linspace(0, 1, len(track))
    arc = progress(track, confidence)
    clock_pose = resample(pose, time, frames)
    arc_pose = resample(pose, arc, frames)
    base_track = resample(track, time, frames * 2)
    base_confidence = resample(confidence, time, frames * 2)
    return (
        clock_pose,
        arc_pose,
        lag_distributions(track, confidence, bins=bins),
        lag_distributions(track, confidence, bins=bins, arc=False),
        base_track,
        base_confidence,
    )
