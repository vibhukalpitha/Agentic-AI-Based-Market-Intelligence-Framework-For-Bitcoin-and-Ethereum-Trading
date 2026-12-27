"""Temporal graph network over the trade features (T-GNN, protocol M3).

Nodes are the features, not order-book levels. A GRU follows every feature through time; then every feature looks at its neighbours
in the same minute. Which features are neighbours is learned once (idea: GDN, Deng and Hooi, 2021), how strong an edge is changes every minute.
The network learns from normal minutes and their generic disturbances only; no manipulation family is ever shown.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from c03.common import config
from c03.models import torch_tools
from c03.models.base import Detector, read_json, write_json
from c03.models.disturb import disturb
from c03.models.sequence import squash


class GraphNet(nn.Module):
    def __init__(self, features, width, place, neighbours, layers, edges):
        super().__init__()
        self.edges, self.neighbours, self.width = edges, min(neighbours, features), width
        self.place = nn.Parameter(torch.randn(features, place) * 0.5)
        self.gru = nn.GRU(1 + place, width, batch_first=True)
        make = lambda f: nn.ModuleList([f() for _ in range(layers)])
        self.ask, self.answer = make(lambda: nn.Linear(width + place, width)), make(lambda: nn.Linear(width + place, width))
        self.message = make(lambda: nn.Linear(width, width))
        self.update = make(lambda: nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width)))
        self.out = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 32), nn.GELU(), nn.Linear(32, 1))

    def follow(self, x):
        """[n, minutes, features] squashed z -> state of every feature after every minute [n, minutes, features, width]."""
        n, minutes, f = x.shape
        place = self.place[None, :, None].expand(n, -1, minutes, -1)
        h = self.gru(torch.cat([x.transpose(1, 2)[..., None], place], -1).reshape(n * f, minutes, -1))[0]
        return h.reshape(n, f, minutes, self.width).transpose(1, 2)

    def weights(self, h, k):
        """Edges of layer k: [..., features, features], every row sums to 1."""
        unit = nn.functional.normalize(self.place, dim=1)
        near = unit @ unit.T
        far = near < near.topk(self.neighbours, 1)[0][:, -1:]
        h = torch.cat([h, self.place.expand(*h.shape[:-1], -1)], -1)
        return (self.ask[k](h) @ self.answer[k](h).transpose(-1, -2) / self.width ** 0.5 + near).masked_fill(far, -1e9).softmax(-1)

    def look_around(self, h):
        """States [..., features, width] -> log-odds of an unusual minute [...]. Without edges a feature only hears itself."""
        for k, (message, update) in enumerate(zip(self.message, self.update)):
            m = message(h)
            h = h + update(torch.cat([h, self.weights(h, k) @ m if self.edges else m], -1))
        return self.out(torch.cat([h.mean(-2), h.amax(-2)], -1)).squeeze(-1)

    def forward(self, x):
        return self.look_around(self.follow(x))

    def newest(self, x):
        return self.look_around(self.follow(x)[:, -1])


class FeatureGraph(Detector):
    name = "feature_graph"
    supervised, edges = False, True

    def __init__(self, features=None):
        self.cfg = config.load("relations")["feature_graph"]
        self.minutes, self.features = self.cfg["minutes"], features
        self.net = GraphNet(features, **{k: self.cfg[k] for k in ("width", "place", "neighbours", "layers")}, edges=self.edges) if features else None

    def fit_sequences(self, x, normal, seed, steps=None):
        """x: [rows, features] without gaps; normal: [n, minutes] rows of normal stretches.
        steps: go on from the present weights for so many steps (protocol M4); None: start new."""
        cfg, dev, how = self.cfg, torch_tools.device(), config.load("unseen")["sequence_transformer"]["disturb"]
        torch.manual_seed(seed)
        if steps is None:
            self.__init__(x.shape[1])
        net, gen = self.net.to(dev).train(), torch.Generator(dev).manual_seed(seed)
        x, normal = torch.as_tensor(x, dtype=torch.float32, device=dev), torch.as_tensor(np.asarray(normal, np.int32), device=dev)
        draw = lambda: x[normal[torch.randint(len(normal), (cfg["batch"],), generator=gen, device=dev)].long()]
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        plan, losses = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps or cfg["steps"]), []
        for _ in range(steps or cfg["steps"]):
            plain = draw()
            changed, unusual = disturb(plain, draw(), gen, how)
            y = torch.cat([torch.zeros_like(unusual), unusual])
            each = nn.functional.binary_cross_entropy_with_logits(net(squash(torch.cat([plain, changed]))), y.clamp(min=0), reduction="none")
            loss = (each * (y >= 0)).sum() / (y >= 0).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            losses.append(loss.detach())
        self.history = [round(float(p.mean()), 4) for p in torch.stack(losses).cpu().tensor_split(10) if len(p)]
        self.net = net.to("cpu").eval()
        return self

    def score(self, x):
        return torch_tools.predict(self.net, x, lambda net, b: net.newest(b), cpu_batch=256, gpu_batch=2048)

    def save(self, folder):
        write_json(folder, "shape.json", {"features": self.features, "training_loss": self.history})
        torch.save(self.net.state_dict(), Path(folder) / "weights.pt")

    @classmethod
    def load(cls, folder):
        s = read_json(folder, "shape.json")
        m = cls(s["features"])
        m.history = s["training_loss"]
        m.net.load_state_dict(torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m


class FeatureGraphNoEdges(FeatureGraph):
    """The same network with every edge removed: shows what the graph itself adds."""
    name = "feature_graph_no_edges"
    edges = False
