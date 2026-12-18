"""Independent pairwise electrostatics and numerical diagnostics."""
from __future__ import annotations
import torch

COULOMB = 14.3996454784255  # eV Angstrom / e**2


def coulomb_energy_forces(x, q, pairs=None):
    """Closed-form reference; no autodiff is used for the force formula."""
    if pairs is None:
        pairs = torch.triu_indices(len(x), len(x), 1, device=x.device).T
    i, j = pairs.T
    delta = x[i] - x[j]
    r = delta.square().sum(-1).sqrt()
    if bool((r.detach() <= 0).any()):
        raise ValueError("Coincident reference particles")
    qq = COULOMB * q[i] * q[j]
    energy = (qq / r).sum()
    fij = qq[:, None] * delta / r[:, None] ** 3
    force = torch.zeros_like(x).index_add(0, i, fij).index_add(0, j, -fij)
    return energy, force


def value_force(fn, x, create_graph=False):
    xx = x if x.requires_grad else x.detach().clone().requires_grad_(True)
    e = fn(xx)
    f, = torch.autograd.grad(-e, xx, create_graph=create_graph)
    return e, f


def directional_fd(fn, x, direction, h):
    return -(fn(x + h * direction) - fn(x - h * direction)) / (2 * h)


def smoothstep5(u):
    t = u.clamp(0, 1)
    def poly(v):return v ** 3 * (10 + v * (-15 + 6 * v))
    # Symmetric evaluation keeps tiny support weights nonnegative near t=1.
    return torch.where(t<=.5,poly(t),1-poly(1-t))


def cutoff_c2(r, on=4.5, off=5.0):
    if not 0 <= on < off:
        raise ValueError("Require 0 <= on < off")
    return 1 - smoothstep5((r - on) / (off - on))


def blend_energy(ea, eb, u):
    s = smoothstep5(u)
    return (1 - s) * ea + s * eb
