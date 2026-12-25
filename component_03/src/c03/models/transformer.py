"""Small transformer encoder over the window (attention idea as in TranAD, Tuli et al. 2022). Score = log-odds of an event."""
from pathlib import Path

import torch
from torch import nn

from c03.common import config
from c03.models import torch_tools
from c03.models.base import Detector, read_json, write_json


class Net(nn.Module):
    def __init__(self, minutes, features, width, heads, layers, dropout):
        super().__init__()
        self.inp = nn.Linear(features, width)
        self.place = nn.Parameter(torch.randn(1, minutes, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 1))

    def forward(self, x):
        h = self.encoder(self.inp(x) + self.place)
        return self.out(torch.cat([h[:, -1], h.mean(dim=1)], dim=1)).squeeze(1)      # newest minute and window average


class Transformer(Detector):
    name = "transformer"

    def __init__(self, **shape):
        self.shape = shape
        self.net = Net(**shape) if shape else None

    def fit(self, x, y, w, x_val, y_val, w_val, seed):
        cfg = config.load("models")["transformer"]
        torch.manual_seed(seed)
        self.__init__(minutes=x.shape[1], features=x.shape[2], **{k: cfg[k] for k in ("width", "heads", "layers", "dropout")})
        loss = nn.BCEWithLogitsLoss(reduction="none")
        self.history = torch_tools.train(self.net, loss, x, y, w, x_val, y_val, w_val, cfg, seed)
        return self

    def score(self, x):
        return torch_tools.predict(self.net, x, lambda net, b: net(b))

    def save(self, folder):
        write_json(folder, "shape.json", {"shape": self.shape, "validation_loss": self.history})
        torch.save(self.net.state_dict(), Path(folder) / "weights.pt")

    @classmethod
    def load(cls, folder):
        s = read_json(folder, "shape.json")
        m = cls(**s["shape"])
        m.history = s["validation_loss"]
        m.net.load_state_dict(torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m
