from dataclasses import replace

import numpy as np
import pytest
import torch

from datasets_preprocessing.geometry import FACE_DIMENSIONS, POSE_DIMENSIONS, Landmarks
from experiments.order_probe import matched_probe
from proposed_model.network import ModelConfig, SignedLagKAN
from xai.explain_clip import infer


def test_order_probe_values():
    values = matched_probe()
    assert values["precedence_mean"] > 0.4
    assert values["reversed_mean"] < -0.4
    assert values["arc_change_under_added_pause"] < 1e-6
    assert values["clock_change_under_added_pause"] > 0.05


@pytest.mark.parametrize(("pose_kind", "pose_dims"), [
    ("articulated", POSE_DIMENSIONS), ("kinematic", POSE_DIMENSIONS),
    ("kinematic", POSE_DIMENSIONS + FACE_DIMENSIONS),
])
def test_full_inference_missing_geometry(pose_kind, pose_dims):
    missing = np.zeros((6, 21, 3), dtype=np.float32)
    raw = Landmarks(missing, missing)
    spec = ModelConfig(4, pose_dims, 17, (0, 8, 32), hidden=8, output_rank=6,
                       pose_width=16, pose_rank=8, mode="tiny", pose_kind=pose_kind)
    model = SignedLagKAN(spec).eval()
    output = infer(model, raw, ["a", "b", "c", "d"], np.arange(6))
    assert output["prediction"] != output["rival"]
    assert output["order_margin_change"] == 0
    assert output["completeness_residual"] == 0
    assert all(v["approximate_event_times"] is None for v in output["evidence"])


def test_mlp_and_ablation_interfaces():
    spec = ModelConfig(4, 166, 17, (0, 8, 32), hidden=8, output_rank=6,
                       pose_width=0, mode="tiny")
    lag = torch.rand(4, 64, 17)
    pose = torch.rand(4, 7, 166)
    for mode in ("dense", "tiny", "mlp", "pose"):
        family = SignedLagKAN(replace(spec, mode=mode))
        assert family(lag, pose).shape == (4, 4)
    unsigned = SignedLagKAN(replace(spec, unsigned=True))
    torch.testing.assert_close(unsigned(lag, pose), unsigned(lag.flip(-1), pose))
