"""One transformer with two jobs over a long stretch of minutes (protocol M2).

  known    has this minute the pattern of a manipulation family that was shown?
  unknown  does this minute not fit the minutes before it? Learned from generic disturbances of normal minutes only

Both jobs share the encoder. Attention looks back only and every minute gets its own label (idea: Time-RCD, Lan et al., ICML 2026;
separate outputs for shown and pseudo anomalies: Ding et al., CVPR 2022).
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from c03.common import config
from c03.models import torch_tools
from c03.models.base import Detector, read_json, write_json
from c03.models.disturb import disturb


JOBS = ("known", "unknown")


def squash(x):
    return torch.sign(x) * torch.log1p(x.abs())


class Net(nn.Module):
    def __init__(self, minutes, features, width, heads, layers, dropout):
        super().__init__()
        self.inp = nn.Linear(features, width)
        self.place = nn.Parameter(torch.randn(1, minutes, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(JOBS)))
        self.register_buffer("past_only", torch.triu(torch.ones(minutes, minutes, dtype=torch.bool), 1), persistent=False)

    def forward(self, x):
        """x: squashed z-values. Two log-odds per minute, in the order of JOBS."""
        return self.out(self.encoder(self.inp(x) + self.place, mask=self.past_only))

    def newest(self, x, state=False):
        """The same numbers as forward(x)[:, -1], about three times faster: the last layer only works for the newest minute.
        state: the inner state of that minute instead of the two numbers."""
        x = self.inp(x) + self.place
        for k, layer in enumerate(self.encoder.layers):
            attention, h, last = layer.self_attn, layer.norm1(x), k == len(self.encoder.layers) - 1
            weight, bias, width = attention.in_proj_weight, attention.in_proj_bias, h.shape[-1]
            heads = lambda t: t.unflatten(-1, (attention.num_heads, -1)).transpose(1, 2)
            q = nn.functional.linear(h[:, -1:] if last else h, weight[:width], bias[:width])
            keys, values = nn.functional.linear(h, weight[width:], bias[width:]).chunk(2, -1)
            mixed = nn.functional.scaled_dot_product_attention(heads(q), heads(keys), heads(values), is_causal=not last)
            x = (x[:, -1:] if last else x) + attention.out_proj(mixed.transpose(1, 2).flatten(2))
            x = x + layer.linear2(nn.functional.gelu(layer.linear1(layer.norm2(x))))
        return self.out[0](x)[:, 0] if state else self.out(x)[:, 0]


class SequenceTransformer(Detector):
    name = "sequence_transformer"

    def __init__(self, **shape):
        self.shape, self.minutes = shape, shape.get("minutes")
        self.net = Net(**shape) if shape else None

    def fit_sequences(self, x, pools, label, weight, seed, steps=None, cfg=None, groups=None):
        """x: [rows, features] without gaps; label per row: 1 event, 0 normal, -1 not used; weight per row.
        pools: {name: newest rows [n] or all rows [n, minutes]}: `normal` (both jobs; also disturbed), `events` and `small_coins` (job `known` only).
        steps: go on from the present weights for so many steps (protocol M4); None: start new.
        cfg: shape and training plan; None: the one of protocol M2.
        groups: number of the group of every feature, for a plan with `mix`: some groups of a stretch then come from another normal stretch (protocol L2, section 8)."""
        cfg, dev = cfg or config.load("unseen")["sequence_transformer"], torch_tools.device()
        torch.manual_seed(seed)
        if steps is None:
            self.__init__(minutes=cfg["minutes"], features=x.shape[1], **{k: cfg[k] for k in ("width", "heads", "layers", "dropout")})
        net, gen = self.net.to(dev).train(), torch.Generator(dev).manual_seed(seed)
        x, label, weight = (torch.as_tensor(np.asarray(a, np.float32), device=dev) for a in (x, label, weight))
        pools, size = {n: torch.as_tensor(np.asarray(p, np.int32), device=dev) for n, p in pools.items() if len(p)}, cfg["batch"]
        back = torch.arange(1 - self.minutes, 1, device=dev)

        def draw(n):
            rows = pools[n][torch.randint(len(pools[n]), (size[n],), generator=gen, device=dev)].long()
            return rows if rows.ndim == 2 else rows[:, None] + back

        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps or cfg["steps"])

        def mean_loss(logit, y, w=1.0):
            each = nn.functional.binary_cross_entropy_with_logits(logit, y.clamp(min=0), reduction="none") * w
            return (each * (y >= 0)).sum() / (y >= 0).sum()

        mix = cfg.get("mix")
        groups = torch.as_tensor(groups, device=dev) if mix else None

        def mixed(v):
            """The same treatment for planted and normal stretches, so that a mixture itself says nothing."""
            if not mix:
                return v
            order = torch.rand(len(v), int(groups.max()) + 1, generator=gen, device=dev).argsort(dim=1).argsort(dim=1)
            many = torch.randint(1, mix["most"] + 1, (len(v), 1), generator=gen, device=dev) * (torch.rand(len(v), 1, generator=gen, device=dev) < mix["share"])
            other = x[pools["normal"][torch.randint(len(pools["normal"]), (len(v),), generator=gen, device=dev)].long()]
            return torch.where((order < many)[:, groups][:, None], other, v)

        losses = []
        for _ in range(steps or cfg["steps"]):
            normal = x[draw("normal")]
            changed, unusual = disturb(normal, x[draw("normal")], gen, cfg["disturb"], groups)
            shown = torch.cat([draw(n) for n in pools if n != "normal"])
            out = net(squash(torch.cat([mixed(normal), changed, mixed(x[shown])])))
            n, zero = len(normal), torch.zeros_like(unusual)
            unknown = mean_loss(out[:2 * n, :, 1], torch.cat([zero, unusual]))
            known = mean_loss(torch.cat([out[:n, :, 0], out[2 * n:, :, 0]]), torch.cat([zero, label[shown]]), torch.cat([zero + 1, weight[shown]]))
            opt.zero_grad(set_to_none=True)
            (known + unknown).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            losses.append(torch.stack([known.detach(), unknown.detach()]))
        parts = torch.stack(losses).cpu().tensor_split(10)
        self.history = {job: [round(float(p[:, k].mean()), 4) for p in parts if len(p)] for k, job in enumerate(JOBS)}
        self.net = net.to("cpu").eval()
        return self

    def both(self, x):
        """[windows, 2] log-odds of the newest minute, in the order of JOBS."""
        return torch_tools.predict(self.net, x, lambda net, b: net.newest(b), cpu_batch=64).reshape(-1, len(JOBS))

    def state(self, x):
        """[windows, width] inner state of the newest minute: what the transformer has made of the whole stretch."""
        return torch_tools.predict(self.net, x, lambda net, b: net.newest(b, state=True), cpu_batch=64)

    def job(self, name):
        """The model seen as a detector with one score."""
        return Job(self, name)

    def save(self, folder):
        write_json(folder, "shape.json", {"shape": self.shape, "training_loss": self.history})
        torch.save(self.net.state_dict(), Path(folder) / "weights.pt")

    @classmethod
    def load(cls, folder):
        s = read_json(folder, "shape.json")
        m = cls(**s["shape"])
        m.history = s["training_loss"]
        m.net.load_state_dict(torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m


class Job:
    """One output of the transformer. Score = log-odds for the newest minute."""

    def __init__(self, model, name):
        self.model, self.minutes, self.k = model, model.minutes, JOBS.index(name)

    def score(self, x):
        return self.model.both(x)[:, self.k]
