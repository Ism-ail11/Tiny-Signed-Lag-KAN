"""Exact contrastive lag attributions for the additive spline classifier."""

from dataclasses import dataclass

import torch

from proposed_model.splines import bounded_basis


@dataclass
class Explanation:
    contributions: torch.Tensor
    baseline: torch.Tensor
    margin: torch.Tensor

    @property
    def residual(self):
        return self.margin - self.baseline - self.contributions.sum(dim=(1, 2))


def symmetrize(lag):
    return (lag + lag.flip(-1)) / 2


def class_margin(logits, chosen, foil):
    return logits.gather(1, chosen[:, None]).squeeze(1) - logits.gather(1, foil[:, None]).squeeze(1)


def explain(model, lag, pose, chosen, foil, reference="order", pose_logits=None):
    if model.config.mode not in ("dense", "tiny"):
        raise ValueError("Exact attribution requires the additive KAN head.")
    selected = model.selected_lags(lag)
    if reference == "order":
        observed, baseline = selected, symmetrize(selected)
    elif reference == "spacing":
        observed, baseline = symmetrize(selected), torch.zeros_like(selected)
    elif reference == "all":
        observed, baseline = selected, torch.zeros_like(selected)
    else:
        raise ValueError(f"Unknown reference: {reference}")

    h = model.lag_hidden(observed)
    base = model.lag_hidden(baseline)
    coefficients = model.margin_coefficients(chosen, foil)
    basis, slope = bounded_basis(h, model.config.basis, derivative=True)
    base_basis = bounded_basis(base, model.config.basis)
    difference = h - base
    output_change = ((basis - base_basis) * coefficients).sum(-1)
    usable = difference.abs() > 1e-6
    divisor = torch.where(usable, difference, torch.ones_like(difference))
    multiplier = torch.where(usable, output_change / divisor, (slope * coefficients).sum(-1))
    curves = model.edge_curves()
    if reference == "order":
        curves = (curves - curves.flip(-1)) / 2
    weights = (multiplier @ curves.flatten(1)).reshape_as(selected)
    values = observed * weights

    intercept = model.lag_bias[chosen] - model.lag_bias[foil]
    if pose_logits is None and model.pose_encoder is not None:
        pose_logits = model.pose_logits(pose)
    if pose_logits is not None:
        intercept = intercept + class_margin(pose_logits, chosen, foil)
    margin = intercept + (basis * coefficients).sum((1, 2))
    baseline_margin = intercept + (base_basis * coefficients).sum((1, 2))
    return Explanation(values, baseline_margin, margin)


def bands(attributions, lag_grid, tolerance=0.12):
    indices = (lag_grid < -tolerance, lag_grid.abs() <= tolerance, lag_grid > tolerance)
    return torch.stack([attributions[..., mask].sum(-1) for mask in indices], dim=-1)


def sampled_order_attribution(model, lag, chosen, foil, steps=16):
    """Benchmark numerical path attribution and the one-step local gradient."""

    if steps < 1:
        raise ValueError("At least one integration step is required.")
    selected = model.selected_lags(lag)
    h = model.lag_hidden(selected)
    base = model.lag_hidden(symmetrize(selected))
    coefficients = model.margin_coefficients(chosen, foil)
    if steps == 1:
        _, slope = bounded_basis(h, model.config.basis, derivative=True)
        multiplier = (slope * coefficients).sum(-1)
    else:
        alpha = torch.linspace(0, 1, steps + 1, device=h.device, dtype=h.dtype)[:, None, None]
        points = base + alpha * (h - base)
        _, slope = bounded_basis(points, model.config.basis, derivative=True)
        paths = (slope * coefficients).sum(-1)
        multiplier = torch.trapezoid(paths, dx=1 / steps, dim=0)
    curve = model.edge_curves()
    odd = (curve - curve.flip(-1)) / 2
    return selected * (multiplier @ odd.flatten(1)).reshape_as(selected)
