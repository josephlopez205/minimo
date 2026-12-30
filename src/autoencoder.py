"""Linear and nonlinear autoencoders in PyTorch. Inputs must already be centered."""
import copy
import time

import numpy as np
import torch
from torch import nn


def build(n, d, hidden=None):
    """hidden=None gives a purely linear autoencoder."""
    if hidden is None:
        return nn.ModuleDict({"enc": nn.Linear(n, d, bias=False),
                              "dec": nn.Linear(d, n, bias=False)})
    return nn.ModuleDict({
        "enc": nn.Sequential(nn.Linear(n, hidden), nn.ELU(), nn.Linear(hidden, d)),
        "dec": nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, n))})


def train(X, X_val, d, hidden=None, epochs=300, patience=None, lr=1e-3, batch=256, seed=0):
    """Mean squared error, Adam. With patience, stop early and restore the best epoch;
    without it, the learning rate decays on a cosine schedule over all epochs."""
    torch.manual_seed(seed)
    X, X_val = (torch.as_tensor(np.asarray(A), dtype=torch.float32) for A in (X, X_val))
    model = build(X.shape[1], d, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = (None if patience
                else torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs))
    history, best, best_state, wait = [], np.inf, None, 0
    start = time.perf_counter()
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(batch):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model["dec"](model["enc"](X[i])), X[i])
            loss.backward()
            opt.step()
        if schedule:
            schedule.step()
        with torch.no_grad():
            history.append([nn.functional.mse_loss(model["dec"](model["enc"](A)), A).item()
                            for A in (X, X_val)])
        if patience:
            if history[-1][1] < best:
                best, best_state, wait = history[-1][1], copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state:
        model.load_state_dict(best_state)
    return model, np.array(history), time.perf_counter() - start


def encode(model, X):
    with torch.no_grad():
        return model["enc"](torch.as_tensor(X, dtype=torch.float32)).numpy().astype(float)


def mse(model, X):
    with torch.no_grad():
        X = torch.as_tensor(X, dtype=torch.float32)
        return nn.functional.mse_loss(model["dec"](model["enc"](X)), X).item()
