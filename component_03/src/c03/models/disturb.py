"""Generic disturbances of normal market minutes (as in CutAddPaste, KDD 2024, and Time-RCD, ICML 2026).

They do not copy any manipulation family: place, length, features, direction and size are drawn at random.
"""
import torch

KINDS = ("paste", "shift", "stretch", "freeze")


def disturb(x, donors, gen, cfg, groups=None):
    """x, donors: [n, minutes, features] in z-values. Returns the disturbed copy and a label per minute:
    1 = disturbed, 0 = untouched, -1 = after the disturbance (not used). groups: number of the group of every feature."""
    n, length, f = x.shape
    rand = lambda *s: torch.rand(*s, generator=gen, device=x.device)
    span = torch.exp(rand(n, 1) * torch.log(torch.tensor(float(cfg["longest"] + 1)))).long().clamp(1, cfg["longest"])
    start = cfg["first"] + (rand(n, 1) * (length - 2 - cfg["first"])).long()
    at = torch.arange(length, device=x.device)[None]
    end = (start + span).clamp(max=length)
    inside, place = (at >= start) & (at < end), at - start
    some = rand(n, f).argsort(dim=1).argsort(dim=1) < 1 + (rand(n, 1) * f).long()              # a random set of 1 to all features
    if groups is not None:                                                                    # whole groups of features instead of single ones
        g = int(groups.max()) + 1
        some = (rand(n, g).argsort(dim=1).argsort(dim=1) < 1 + (rand(n, 1) * g).long())[:, groups]
    kind = (rand(n) * len(KINDS)).long()[:, None, None]

    pasted = donors.gather(1, place.clamp(0, length - 1)[:, :, None].expand(-1, -1, f))        # minutes of another day
    lo, hi = (torch.log(torch.tensor(float(v))) for v in cfg["shift_z"])
    size = torch.exp(lo + (hi - lo) * rand(n, 1, f)) * (rand(n, 1, f) < 0.5).float().mul(2).sub(1)
    u = (place / (end - start - 1).clamp(min=1)).clamp(0, 1)[:, :, None]
    shape = (rand(n) * 3).long()[:, None, None]
    profile = torch.where(shape == 0, torch.ones_like(u), torch.where(shape == 1, torch.where(end - start == 1, 1.0, u[:, :, 0])[:, :, None], 1 - 0.8 * u))
    shifted = x + size * profile * (0.6 + 0.8 * rand(n, length, f))
    lo, hi = (torch.log(torch.tensor(float(v))) for v in cfg["stretch"])
    stretched = x * torch.exp(lo + (hi - lo) * rand(n, 1, 1))
    first = x.gather(1, start[:, :, None].expand(-1, -1, f))
    frozen = first + 0.1 * (x - first)

    new = torch.where(kind == 0, pasted, torch.where(kind == 1, shifted, torch.where(kind == 2, stretched, frozen)))
    chosen = some[:, None, :] | ((kind == 0) & (rand(n, 1, 1) < 0.5))                           # half of the pastes replace every feature
    out = torch.where(inside[:, :, None] & chosen, new, x).clamp(-cfg["clip"], cfg["clip"])
    return out, inside.float() - (at >= end).float()
