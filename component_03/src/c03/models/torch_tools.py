"""Training loop shared by the two neural detectors."""
import copy

import numpy as np
import torch

from c03.models.base import squash


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def train(net, loss_fn, x, target, w, x_val, target_val, w_val, cfg, seed):
    """AdamW with early stopping on the validation loss; the best epoch is kept."""
    dev = device()
    net.to(dev)
    gen = torch.Generator().manual_seed(seed)
    to = lambda a: None if a is None else torch.as_tensor(np.asarray(a, dtype=np.float32))
    x, target, w, x_val, target_val, w_val = map(to, (squash(x), target, w, squash(x_val), target_val, w_val))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    pick = lambda a, i: None if a is None else a[i].to(dev, non_blocking=True)

    def mean_loss(xs, ts, ws, i):
        xb, wb = pick(xs, i), pick(ws, i)
        each = loss_fn(net(xb), pick(ts, i) if ts is not None else xb)
        return (each * wb).sum() / wb.sum() if wb is not None else each.mean()

    best, best_loss, bad, history = None, np.inf, 0, []
    for _ in range(cfg["epochs"]):
        net.train()
        for i in torch.randperm(len(x), generator=gen).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            mean_loss(x, target, w, i).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            parts = [(mean_loss(x_val, target_val, w_val, i).item(), float(w_val[i].sum()) if w_val is not None else len(i))
                     for i in torch.arange(len(x_val)).split(8192)]
        loss = sum(a * b for a, b in parts) / sum(b for _, b in parts)
        history.append(round(loss, 6))
        if loss < best_loss - 1e-5:
            best, best_loss, bad = copy.deepcopy(net.state_dict()), loss, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best)
    net.to("cpu").eval()
    return history


def predict(net, x, fn, cpu_batch=8192, gpu_batch=8192):
    """fn(net, batch) -> one number (or one row) per window. Small batches stay in the cache of a CPU."""
    dev = device()
    size = gpu_batch if dev == "cuda" else cpu_batch
    net.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), size):
            out.append(fn(net, torch.as_tensor(squash(x[i:i + size]).astype(np.float32)).to(dev)).float().cpu().numpy())
    net.to("cpu")
    return np.concatenate(out).astype(np.float64) if out else np.empty(0)
