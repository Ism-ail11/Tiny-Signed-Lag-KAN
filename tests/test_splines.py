from dataclasses import replace

import pytest
import torch

from experiments.combine_pose import combine
from model_compression.quantization import enable_qat, export_int8, finish_qat, load_int8
from proposed_model.network import ModelConfig, PoseBranchConfig, SignedLagKAN
from proposed_model.splines import cubic_basis, symmetric_bank
from xai.contrastive import class_margin, explain, symmetrize


def configuration(mode):
    return ModelConfig(classes=5, pose_dims=12, lag_bins=21, pairs=(0, 2, 4),
                       hidden=9, output_rank=7, pose_width=0, mode=mode)


def test_partition_symmetry_and_slope():
    raw = torch.linspace(-1, 1, 101, dtype=torch.double).requires_grad_()
    basis, derivative = cubic_basis(raw, 8, derivative=True)
    assert torch.allclose(basis.sum(-1), torch.ones_like(raw))
    assert torch.allclose(basis, basis.flip(0, 1))
    weights = torch.arange(8, dtype=raw.dtype)
    gradient = torch.autograd.grad((basis @ weights).sum(), raw)[0]
    assert torch.allclose(gradient, derivative @ weights)
    parity = symmetric_bank(torch.randn(4, 8), 2) @ basis.float().T
    assert torch.allclose(parity[:2], parity[:2].flip(-1), atol=2e-6)
    assert torch.allclose(parity[2:], -parity[2:].flip(-1), atol=2e-6)


@pytest.mark.parametrize("mode", ["dense", "tiny"])
@pytest.mark.parametrize("reference", ["order", "spacing", "all"])
def test_explanation_closes_and_matches_forward(mode, reference):
    torch.manual_seed(8)
    model = SignedLagKAN(configuration(mode)).double().eval()
    lag = torch.rand(8, 5, 21, dtype=torch.double) / 12
    pose = torch.zeros(8, 5, 12, dtype=torch.double)
    selected = torch.arange(8) % 5
    foil = (selected + 1) % 5
    result = explain(model, lag, pose, selected, foil, reference)
    assert result.residual.abs().max() < 4e-7
    input_ = symmetrize(lag) if reference == "spacing" else lag
    prior = symmetrize(lag) if reference == "order" else torch.zeros_like(lag)
    assert torch.allclose(result.margin, class_margin(model(input_, pose), selected, foil))
    assert torch.allclose(result.baseline, class_margin(model(prior, pose), selected, foil))


def test_symmetric_input_has_zero_order_effect():
    lags = torch.ones(3, 5, 21) * 0.03
    model = SignedLagKAN(configuration("tiny")).eval()
    pose = torch.zeros(3, 2, 12)
    chosen = torch.tensor([0, 2, 0])
    foil = torch.tensor([1, 3, 1])
    values = explain(model, lags, pose, chosen, foil)
    assert values.contributions.sum(-1).abs().max() < 1e-6
    assert torch.allclose(values.margin, values.baseline)


@pytest.mark.parametrize("pose_kind", [None, "gru"])
def test_int8_and_qat_round_trip(tmp_path, pose_kind):
    spec = configuration("tiny")
    if pose_kind is not None:
        spec = replace(spec, pose_kind=pose_kind, pose_width=12, pose_rank=8)
    model = SignedLagKAN(spec).eval()
    lag = torch.rand(4, 5, 21)
    pose = torch.randn(4, 3, 12)
    enable_qat(model)
    output = model(lag, pose)
    output.sum().backward()
    packed = finish_qat(model)
    assert torch.allclose(packed(lag, pose), output)
    path = tmp_path / "compact.npz"
    export_int8(packed, path)
    deployed = load_int8(path)
    deployed_result = deployed(lag, pose)
    assert torch.allclose(output, deployed_result, atol=3e-5)
    labels = torch.arange(len(lag))
    xai = explain(deployed, lag, pose, labels, (labels + 1) % 5)
    assert xai.residual.abs().max() < 1e-5


def test_compact_full_pose_margin():
    spec = ModelConfig(classes=6, pose_dims=15, lag_bins=15, pairs=(0, 1),
                       pose_stride=2, mode="tiny", pose_width=12, pose_rank=8)
    model = SignedLagKAN(spec).eval()
    lag = torch.rand(3, 2, 15)
    pose = torch.randn(3, 13, 15)
    chosen, foil = torch.tensor([1, 0, 2]), torch.tensor([0, 2, 3])
    result = explain(model, lag, pose, chosen, foil)
    assert torch.allclose(result.margin, class_margin(model(lag, pose), chosen, foil), atol=2e-6)
    assert result.residual.abs().max() < 2e-6


def test_closed_form_matches_fine_path_integration():
    from xai.contrastive import sampled_order_attribution

    torch.manual_seed(2)
    model = SignedLagKAN(configuration("tiny")).double().eval()
    lag = torch.rand(2, 5, 21, dtype=torch.double) / 10
    pose = torch.zeros(2, 2, 12, dtype=torch.double)
    chosen, foil = torch.tensor([1, 0]), torch.tensor([0, 3])
    exact = explain(model, lag, pose, chosen, foil).contributions
    approximate = sampled_order_attribution(model, lag, chosen, foil, steps=128)
    torch.testing.assert_close(exact, approximate, atol=1e-7, rtol=1e-3)


@pytest.mark.parametrize(("pose_dims", "pose_kind"), [
    (15, "temporal"), (15, "temporal_attention"), (166, "kinematic"), (166, "transformer"),
])
def test_dual_pose_is_average_and_keeps_complete_explanations(pose_dims, pose_kind):
    spec = ModelConfig(classes=6, pose_dims=pose_dims, lag_bins=15, pairs=(0, 1),
                       pose_stride=2, mode="tiny", pose_width=12, pose_rank=8,
                       pose_kind=pose_kind)
    one = SignedLagKAN(spec).eval()
    two = SignedLagKAN(replace(spec, pose_views=2)).eval()
    two.load_state_dict(one.state_dict())
    lag = torch.rand(3, 2, 15)
    first, second = torch.rand(3, 14, pose_dims), torch.rand(3, 14, pose_dims)
    joined = torch.cat((first, second), dim=1)
    logits = two(lag, joined)
    torch.testing.assert_close(logits, (one(lag, first) + one(lag, second)) / 2)
    torch.testing.assert_close(two(lag, first, single_pose_view=True), one(lag, first))
    chosen, foil = torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3])
    assert explain(two, lag, joined, chosen, foil).residual.abs().max() < 2e-6


@pytest.mark.parametrize("aux_mode", ["tiny", "pose"])
def test_combined_checkpoint_preserves_logits_and_additive_attribution(tmp_path, aux_mode):
    torch.manual_seed(17)
    spec = ModelConfig(5, 12, 21, (3, 0, 2), hidden=6, output_rank=7,
                       pose_width=12, pose_rank=8, mode="tiny", pose_views=2)
    primary = SignedLagKAN(spec).eval()
    aux_config = replace(spec, mode=aux_mode, pairs=(1, 3), hidden=9, output_rank=8,
                         pose_kind="temporal_attention", pose_width=16, pose_rank=10)
    auxiliary = SignedLagKAN(aux_config).eval()
    with torch.no_grad():
        auxiliary.pose_encoder.context_out.weight.normal_(std=0.1)
    model = combine(primary, auxiliary, 0.7, 0.4)
    lag = torch.rand(4, 4, 21) * 0.12
    pose = torch.rand(4, 24, 12)
    with torch.no_grad():
        torch.testing.assert_close(model(lag, pose), 0.7 * primary(lag, pose) + 0.4 * auxiliary(lag, pose),
                                   atol=2e-6, rtol=1e-5)
        checkpoint = tmp_path / "combined.int8.npz"
        export_int8(model, checkpoint)
        deployed = load_int8(checkpoint)
        chosen = torch.arange(4)
        foil = chosen + 1
        result = explain(deployed, lag, pose, chosen, foil)
        torch.testing.assert_close(result.margin, class_margin(deployed(lag, pose), chosen, foil), atol=2e-6, rtol=1e-5)
        assert result.residual.abs().max() < 2e-6


def test_calibrated_pose_mix_round_trip_preserves_margin(tmp_path):
    spec = ModelConfig(5, 12, 21, (0, 1, 2), hidden=6, pose_width=12, pose_rank=8,
                       mode="tiny", pose_views=2, pose_aux_kind="gru", pose_aux_stride=2,
                       pose_extra_branches=(PoseBranchConfig("segments", 12, 8, False, 3),),
                       pose_view_weights=((0.4, 0.5), (0.1, 0.2), (0.3, 0.1)))
    model = SignedLagKAN(spec).eval()
    checkpoint = tmp_path / "view_mix.int8.npz"
    export_int8(model, checkpoint)
    deployed = load_int8(checkpoint)
    assert deployed.config.pose_extra_branches == spec.pose_extra_branches
    assert deployed.config.pose_view_weights == spec.pose_view_weights

    lag = torch.rand(4, 3, 21) * 0.12
    views = (torch.rand(4, 16, 12), torch.rand(4, 16, 12))
    pose = torch.cat(views, dim=1)
    with torch.no_grad():
        expected = torch.zeros(4, spec.classes)
        for encoder, weights, stride in zip(deployed.pose_branches(), spec.pose_view_weights, (1, 2, 3)):
            for view, weight in zip(views, weights):
                features = torch.nn.functional.avg_pool1d(
                    view.transpose(1, 2), stride, ceil_mode=True).transpose(1, 2)
                expected.add_(encoder(features), alpha=weight)
        torch.testing.assert_close(deployed.pose_logits(pose), expected, atol=1e-6, rtol=1e-5)
        winner, foil = deployed(lag, pose).topk(2, dim=1).indices.T
        result = explain(deployed, lag, pose, winner, foil)
        torch.testing.assert_close(result.margin, class_margin(deployed(lag, pose), winner, foil),
                                   atol=2e-6, rtol=1e-5)
        assert result.residual.abs().max() < 2e-6
