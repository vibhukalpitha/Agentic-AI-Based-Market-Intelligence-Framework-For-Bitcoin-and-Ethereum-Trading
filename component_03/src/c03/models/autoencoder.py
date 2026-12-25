"""Dense autoencoder trained on normal minutes only (Sakurada and Yairi 2014). Score = reconstruction error."""
from pathlib import Path

import torch
from torch import nn

from c03.common import config
from c03.models import torch_tools
from c03.models.base import Detector, read_json, write_json


def network(inputs, hidden):
    wide, code = hidden
    return nn.Sequential(nn.Flatten(), nn.Linear(inputs, wide), nn.ReLU(), nn.Linear(wide, code), nn.ReLU(),
                         nn.Linear(code, wide), nn.ReLU(), nn.Linear(wide, inputs))


def error(output, x):
    return ((output - x.flatten(1)) ** 2).mean(dim=1)


class Autoencoder(Detector):
    name = "autoencoder"
    supervised = False

    def __init__(self, shape=None, hidden=None):
        self.shape, self.hidden = shape, hidden
        self.net = network(shape[0] * shape[1], hidden) if shape else None

    def fit(self, x, y, w, x_val, y_val, w_val, seed):
        cfg = config.load("models")["autoencoder"]
        torch.manual_seed(seed)
        self.__init__(tuple(x.shape[1:]), list(cfg["hidden"]))
        self.history = torch_tools.train(self.net, error, x, None, None, x_val, None, None, cfg, seed)
        return self

    def score(self, x):
        return torch_tools.predict(self.net, x, lambda net, b: error(net(b), b))

    def save(self, folder):
        write_json(folder, "shape.json", {"shape": self.shape, "hidden": self.hidden, "validation_loss": self.history})
        torch.save(self.net.state_dict(), Path(folder) / "weights.pt")

    @classmethod
    def load(cls, folder):
        s = read_json(folder, "shape.json")
        m = cls(tuple(s["shape"]), s["hidden"])
        m.history = s["validation_loss"]
        m.net.load_state_dict(torch.load(Path(folder) / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m
