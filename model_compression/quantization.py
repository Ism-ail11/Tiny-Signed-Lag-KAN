"""Portable weight-only INT8 artifacts with FP32 inference accumulation."""

import json
from pathlib import Path

import numpy as np
import torch

from proposed_model.network import ModelConfig, SignedLagKAN


def quantize_tensor(value):
    # Per-output slice symmetric quantization. Parity is imposed on spline
    # coefficients after dequantization, keeping mirrored values exact.
    dimensions = tuple(range(1, value.ndim))
    scale = value.abs().amax(dim=dimensions, keepdim=True).clamp_min(1e-8) / 127.0
    packed = (value / scale).round().clamp(-127, 127).to(torch.int8)
    return packed, scale


def export_int8(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    config = model.config.as_dict()
    arrays["__config__"] = np.frombuffer(json.dumps(config).encode(), dtype=np.uint8)
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu()
        if value.is_floating_point() and value.ndim >= 2:
            packed, scale = quantize_tensor(value)
            arrays[f"q:{name}"] = packed.numpy()
            arrays[f"s:{name}"] = scale.numpy()
        else:
            arrays[f"v:{name}"] = value.numpy()
    temporary = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_int8(path, device="cpu"):
    with np.load(path, allow_pickle=False) as archive:
        config = ModelConfig(**json.loads(archive["__config__"].tobytes()))
        model = SignedLagKAN(config)
        state = {}
        for tag in archive.files:
            if tag.startswith("q:"):
                name = tag[2:]
                packed = torch.from_numpy(archive[tag].copy()).float()
                scale = torch.from_numpy(archive[f"s:{name}"].copy())
                state[name] = packed * scale
            elif tag.startswith("v:"):
                state[tag[2:]] = torch.from_numpy(archive[tag].copy())
    model.load_state_dict(state)
    return model.to(device).eval()


class FakeQuantization(torch.nn.Module):
    def forward(self, weight):
        tensor, scale = quantize_tensor(weight.detach())
        dequantized = tensor * scale
        return weight + (dequantized - weight).detach()


def enable_qat(model):
    for layer in list(model.modules()):
        for name, weight in list(layer.named_parameters(recurse=False)):
            if weight.is_floating_point() and weight.ndim >= 2:
                torch.nn.utils.parametrize.register_parametrization(layer, name, FakeQuantization())
    return model


def finish_qat(model):
    # The recurrent encoder may cache non-leaf parametrized weights after a forward pass.
    # Restore the parameter state into a fresh module before removing parametrizations.
    parameter = next(model.parameters())
    with torch.random.fork_rng(devices=[]):
        clean = SignedLagKAN(model.config).to(device=parameter.device, dtype=parameter.dtype)
    if any(torch.nn.utils.parametrize.is_parametrized(layer) for layer in model.modules()):
        enable_qat(clean)
    clean.load_state_dict(model.state_dict())
    for layer in list(clean.modules()):
        if torch.nn.utils.parametrize.is_parametrized(layer):
            for name in list(layer.parametrizations):
                torch.nn.utils.parametrize.remove_parametrizations(layer, name, leave_parametrized=True)
    return clean.eval()
