import numpy as np

from datasets_preprocessing.geometry import FACE_IDS, Landmarks, face_geometry, features
from datasets_preprocessing.lags import lag_distributions, progress


def probe(order):
    if order == "first":
        left = [0, 1, 1]
        right = [0, 0, 1]
    else:
        left = [0, 0, 1]
        right = [0, 1, 1]
    coordinates = np.zeros((3, 22), dtype=np.float32)
    coordinates[:, 0], coordinates[:, 3] = left, right
    return coordinates


def test_order_reversal_same_endpoints_and_movement():
    a, b = probe("first"), probe("second")
    np.testing.assert_equal(a[[0, -1]], b[[0, -1]])
    np.testing.assert_equal(np.abs(np.diff(a, axis=0)).sum(0), np.abs(np.diff(b, axis=0)).sum(0))
    a = lag_distributions(a, np.ones_like(a), bins=40, pair_indices=(0,))[0]
    b = lag_distributions(b, np.ones_like(b), bins=40, pair_indices=(0,))[0]
    offsets = np.linspace(-1, 1, len(a))
    assert a @ offsets > 0.4
    assert b @ offsets < -0.4
    assert abs(a @ offsets + b @ offsets) < 0.03


def test_inserting_pause_and_subdividing_path():
    a = probe("first")
    b = np.vstack((a[0], a[0] + (a[1] - a[0]) * .15, a[1],
                   a[1], a[1] + (a[2] - a[1]) * .8, a[2]))
    first = lag_distributions(a, np.ones_like(a))
    second = lag_distributions(b, np.ones_like(b))
    np.testing.assert_allclose(first, second, atol=2e-7)


def test_missing_hand_and_static_clip():
    hand = np.zeros((5, 21, 3))
    hand[2] = np.nan
    pose, track, confidence = features(Landmarks(hand, hand))
    assert np.isfinite(pose).all() and np.isfinite(track).all()
    assert not confidence.any()
    assert not lag_distributions(track, confidence).any()
    assert np.array_equal(progress(track), np.linspace(0, 1, len(track)))


def test_face_geometry_uses_the_same_frame_after_image_transform():
    face = np.random.default_rng(17).uniform(0.25, 0.45, (6, len(FACE_IDS), 3)).astype(np.float32)
    face[:, 0] = (0.20, 0.35, 0.03)
    face[:, 1] = (0.55, 0.38, 0.04)
    angle = 0.42
    rotation = np.array(((np.cos(angle), -np.sin(angle), 0),
                         (np.sin(angle), np.cos(angle), 0), (0, 0, 1)))
    shifted = 1.6 * (face @ rotation.T) + (0.18, 0.10, -0.31)
    np.testing.assert_allclose(face_geometry(face, len(face)), face_geometry(shifted, len(face)),
                               atol=2e-6)
