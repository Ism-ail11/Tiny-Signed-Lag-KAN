"""Convert common MediaPipe-style landmark tracks into named movement channels."""

from dataclasses import dataclass

import numpy as np


POSE_IDS = (0, 11, 12, 13, 14, 15, 16)
MOUTH_IDS = (0, 17, 13, 14, 61, 291, 78, 308)
FACE_IDS = (33, 263, 133, 362, 159, 145, 386, 374, 70, 105, 107, 336, 334, 300, *MOUTH_IDS)
POSE_DIMENSIONS = 166
FACE_DIMENSIONS = 3 * len(FACE_IDS) + 1


@dataclass(frozen=True)
class Landmarks:
    left: np.ndarray
    right: np.ndarray
    pose: np.ndarray | None = None
    mouth: np.ndarray | None = None
    face: np.ndarray | None = None


def interpolate_gaps(points):
    points = np.asarray(points, dtype=np.float32)[..., :3].copy()
    if points.shape[-1] == 2:
        points = np.pad(points, ((0, 0), (0, 0), (0, 1)))
    valid = np.isfinite(points).all(-1) & (np.abs(points[..., :2]).sum(-1) > 1e-9)
    positions = np.arange(len(points))
    for point in range(points.shape[1]):
        mask = valid[:, point]
        if mask.all():
            continue
        if mask.any():
            for coord in range(3):
                points[:, point, coord] = np.interp(
                    positions, positions[mask], points[mask, point, coord]
                )
        else:
            points[:, point] = 0.0
    return points, valid


def _length(x):
    return np.sqrt(np.sum(x * x, axis=-1))


ARTICULATORS = tuple(
    f"{side}_{kind}"
    for side in ("left", "right")
    for kind in ("wrist_x", "wrist_y", "wrist_depth", "hand_opening",
                 "thumb_index_gap", "index_extension", "palm_normal_x",
                 "palm_normal_y", "palm_normal_z", "chin_approach")
) + ("hands_approach", "left_wrist_height_relative_to_right")

# Each quadruple specifies channel, direction, channel, direction. Positive
# wrist_y is upward. Positive chin_approach means moving toward the nose.
PAIR_DEFINITIONS = tuple(
    (offset + axis, direction, offset + shape, shape_direction)
    for offset in (0, 10)
    for axis, direction in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (9, 1))
    for shape, shape_direction in ((3, 1), (3, -1), (4, -1), (8, 1))
) + (
    (0, 1, 10, 1), (0, -1, 10, -1), (1, 1, 11, 1), (1, -1, 11, -1),
    (1, 1, 11, -1), (1, -1, 11, 1), (3, 1, 13, 1), (3, -1, 13, -1),
    (20, 1, 3, -1), (20, 1, 13, -1), (20, -1, 3, 1), (20, -1, 13, 1),
    (9, 1, 19, 1), (7, 1, 17, -1), (5, 1, 15, 1), (21, 1, 20, 1),
)

EVENT_NAMES = {
    "wrist_x": ("wrist shifts toward positive image x", "wrist shifts toward negative image x"),
    "wrist_y": ("wrist rises", "wrist lowers"),
    "wrist_depth": ("wrist moves in positive depth", "wrist moves in negative depth"),
    "hand_opening": ("hand opens", "hand closes"),
    "thumb_index_gap": ("thumb and index separate", "thumb and index approach"),
    "index_extension": ("index extends", "index retracts"),
    "palm_normal_x": ("palm normal turns toward positive x", "palm normal turns toward negative x"),
    "palm_normal_y": ("palm normal turns upward", "palm normal turns downward"),
    "palm_normal_z": ("palm normal turns toward positive z", "palm normal turns toward negative z"),
    "chin_approach": ("wrist approaches nose region", "wrist leaves nose region"),
}


def event_label(channel, direction):
    name = ARTICULATORS[channel]
    if channel == 20:
        return "hands approach" if direction > 0 else "hands separate"
    if channel == 21:
        return "relative wrist height increases" if direction > 0 else "relative wrist height decreases"
    side, kind = name.split("_", 1)
    return f"{side} {EVENT_NAMES[kind][int(direction < 0)]}"


def pair_labels():
    return [
        f"{event_label(i, di)} → {event_label(j, dj)}"
        for i, di, j, dj in PAIR_DEFINITIONS
    ]


def _safe_center(points, valid):
    if valid.any():
        return np.median(points[valid], axis=0)
    return np.zeros(3, dtype=np.float32)


def face_geometry(face, frames):
    """Express eyelid, eyebrow, and lip landmarks in an eye-centered frame."""
    if face is None:
        return np.zeros((frames, FACE_DIMENSIONS), dtype=np.float32)
    face = np.asarray(face)
    if face.shape == (frames, 468, 3):
        face = face[:, FACE_IDS]
    if face.shape != (frames, len(FACE_IDS), 3):
        raise ValueError("Face landmarks must contain the full mesh or the selected face points.")
    points, observed = interpolate_gaps(face)
    direction = points[:, 1, :2] - points[:, 0, :2]
    distance = _length(direction)
    valid = observed[:, :2].all(1) & (distance > 1e-5)
    if not valid.any():
        return np.zeros((frames, FACE_DIMENSIONS), dtype=np.float32)
    scale = np.median(distance[valid])
    axis = direction / np.maximum(distance[:, None], 1e-5)
    local = (points - points[:, :2].mean(1, keepdims=True)) / scale
    horizontal = local[..., 0] * axis[:, None, 0] + local[..., 1] * axis[:, None, 1]
    vertical = local[..., 0] * axis[:, None, 1] - local[..., 1] * axis[:, None, 0]
    shape = np.stack((horizontal, vertical, local[..., 2]), axis=-1)
    shape[:, ~observed.any(0)] = 0
    return np.column_stack((shape.reshape(frames, -1).clip(-4, 4), valid))


def features(raw, include_face=False):
    """Return pose features, event coordinates, and per-channel confidence."""
    left, l_valid = interpolate_gaps(raw.left)
    right, r_valid = interpolate_gaps(raw.right)
    frames = len(left)
    if frames == 0 or len(right) != frames:
        raise ValueError("Both hands require the same nonempty time axis.")

    if raw.pose is None:
        pose = np.zeros((frames, 7, 3), dtype=np.float32)
        pose_valid = np.zeros((frames, 7), dtype=bool)
    else:
        pose, pose_valid = interpolate_gaps(raw.pose)
        if pose.shape[1] != 7:
            raise ValueError("Pose must contain nose, shoulders, elbows and wrists.")

    has_shoulders = pose_valid[:, 1] & pose_valid[:, 2]
    if has_shoulders.any():
        base = (pose[:, 1] + pose[:, 2]) / 2.0
        scale = np.median(_length((pose[:, 1] - pose[:, 2])[has_shoulders, :2]))
        scale = max(float(scale), 1e-4)
    else:
        base = np.zeros((frames, 3), dtype=np.float32)
        base[:, :2] = 0.5
        scale = 0.30

    relative_pose = (pose - base[:, None]) / scale
    relative_pose[..., 1] *= -1.0
    relative_pose[:, ~pose_valid.any(0)] = 0.0
    head = relative_pose[:, 0]

    parts = [relative_pose.reshape(frames, -1)]
    articulators = []
    reliability = []
    wrists = []
    wrist_confidence = []
    fingertips = (4, 8, 12, 16, 20)
    roots = (1, 5, 9, 13, 17)
    for hand, valid, wrist_id in ((left, l_valid, 5), (right, r_valid, 6)):
        tracked = valid[:, 0]
        good_shape = tracked & (valid.sum(1) >= 15)
        wrist = hand[:, 0].copy()
        if tracked.any():
            keep = tracked | ~pose_valid[:, wrist_id]
            wrist[~keep, :2] = pose[~keep, wrist_id, :2]
        elif pose_valid[:, wrist_id].any():
            wrist[:, :2] = pose[:, wrist_id, :2]
        wrist[:, 2] = pose[:, wrist_id, 2]
        location = (wrist - base) / scale
        location[:, 1] *= -1.0
        loc_conf = tracked | pose_valid[:, wrist_id]
        if not loc_conf.any():
            location[:] = 0
        if not pose_valid[:, wrist_id].any():
            location[:, 2] = 0

        # Hand depth is local to the wrist and used only in within-hand shape.
        local = hand - hand[:, :1]
        local[..., 1] *= -1.0
        palm = _length(local[:, 9])
        usable_palm = palm[good_shape & (palm > 1e-6)]
        denom = max(float(np.median(usable_palm)), 1e-5) if usable_palm.size else 1.0
        local = local / denom
        hand_opening = _length(local[:, fingertips] - local[:, roots]).mean(1)
        pinch = _length(local[:, 4] - local[:, 8])
        index = _length(local[:, 8] - local[:, 5])
        normal = np.cross(local[:, 5], local[:, 17])
        normal /= np.maximum(_length(normal)[:, None], 1e-5)
        close_to_nose = -_length((location - head)[:, :2])
        if not pose_valid[:, 0].any() or not loc_conf.any():
            close_to_nose[:] = 0.0
        channel = np.column_stack((location, hand_opening, pinch, index, normal, close_to_nose))
        confidence = np.column_stack((
            loc_conf, loc_conf, pose_valid[:, wrist_id], good_shape, good_shape, good_shape,
            good_shape, good_shape, good_shape, loc_conf & pose_valid[:, 0],
        )).astype(np.float32)
        # Observation masks are also passed to the pose encoder.
        parts.extend((location, np.clip(local[:, 1:].reshape(frames, -1), -4, 4),
                      hand_opening[:, None], pinch[:, None], normal,
                      tracked.astype(np.float32)[:, None]))
        articulators.append(channel)
        reliability.append(confidence)
        wrists.append(location)
        wrist_confidence.append(loc_conf)

    joint = wrist_confidence[0] & wrist_confidence[1]
    both_hands = np.column_stack((
        -_length((wrists[0] - wrists[1])[:, :2]),
        wrists[0][:, 1] - wrists[1][:, 1],
    ))
    if not joint.any():
        both_hands[:] = 0
    parts.append(both_hands)
    mouth_points = raw.mouth
    if mouth_points is None and include_face and raw.face is not None:
        mouth_points = (raw.face[:, MOUTH_IDS] if raw.face.shape[1] == 468
                        else raw.face[:, -len(MOUTH_IDS):])
    if mouth_points is not None:
        mouth, observed = interpolate_gaps(mouth_points)
        center = (mouth.mean(1) - base) / scale
        extent = (mouth[..., :2].max(1) - mouth[..., :2].min(1)) / scale
        target = np.column_stack((center, extent))
        if not observed.any():
            target[:] = 0
    else:
        target = np.zeros((frames, 5), dtype=np.float32)
    parts.append(target)
    if include_face:
        parts.append(face_geometry(raw.face, frames))
    positions = np.column_stack(parts).astype(np.float32)
    track = np.column_stack((*articulators, both_hands)).astype(np.float32)
    confidence = np.column_stack((*reliability, joint, joint)).astype(np.float32)
    return np.clip(positions, -9, 9), np.clip(track, -9, 9), confidence
