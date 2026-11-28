"""Local cubic B-splines with a symmetric grid and an analytic derivative."""

import torch


def cubic_basis(x, width, derivative=False):
    if width < 4:
        raise ValueError("A cubic spline requires at least four coefficients.")
    coordinate = (x.clamp(-1, 1) + 1) * (width - 3) / 2
    start = coordinate.floor().to(torch.long).clamp(max=width - 4)
    u = coordinate - start
    values = torch.stack((
        (1 - u) ** 3,
        3 * u ** 3 - 6 * u * u + 4,
        -3 * u ** 3 + 3 * u * u + 3 * u + 1,
        u ** 3,
    ), dim=-1) / 6
    index = start.unsqueeze(-1) + torch.arange(4, device=x.device)
    target = x.new_zeros((*x.shape, width))
    basis = target.scatter(-1, index, values)
    if not derivative:
        return basis
    slopes = torch.stack((
        -3 * (1 - u) ** 2,
        9 * u * u - 12 * u,
        -9 * u * u + 6 * u + 3,
        3 * u * u,
    ), dim=-1) * (width - 3) / 12
    slopes = slopes * ((x >= -1) & (x <= 1)).unsqueeze(-1)
    return basis, target.scatter(-1, index, slopes)


def bounded_basis(hidden, width, derivative=False):
    x = hidden.tanh()
    if not derivative:
        return cubic_basis(x, width)
    basis, slope = cubic_basis(x, width, derivative=True)
    return basis, slope * (1 - x.square()).unsqueeze(-1)


def symmetric_bank(bank, even_count):
    reflected = bank.flip(-1)
    even = (bank[:even_count] + reflected[:even_count]) / 2
    odd = (bank[even_count:] - reflected[even_count:]) / 2
    return torch.cat((even, odd), dim=0)
