"""Small 1D CNN on the raw 30 s window (central + frontal, 100 Hz). Trained from scratch
with class-balanced cross-entropy; fixed recipe, no tuning on test labs."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

SCALE_UV = 50.0
EPOCHS = 25


class Net(nn.Module):
    def __init__(self, c_in: int = 2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.MaxPool1d(4))
        self.f = nn.Sequential(block(c_in, 16), block(16, 32), block(32, 64),
                               nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.5))
        self.out = nn.Linear(64, 2)

    def forward(self, x):
        return self.out(self.f(x))


def _prep(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.clip(X / SCALE_UV, -10, 10).astype(np.float32))


def fit_predict_cnn(X_tr: np.ndarray, y_tr: np.ndarray, X_list: list[np.ndarray],
                    seed: int = 0) -> list[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    net = Net(X_tr.shape[1])
    w = torch.tensor(len(y_tr) / (2 * np.bincount(y_tr, minlength=2).clip(1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, yt = _prep(X_tr), torch.from_numpy(y_tr.astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        for b in torch.randperm(len(yt), generator=g).split(64):
            if len(b) < 2:
                continue
            # augmentation: random circular time shift (up to 2 s)
            xb = torch.roll(Xt[b], int(torch.randint(-200, 201, (1,), generator=g)), dims=2)
            opt.zero_grad()
            lossf(net(xb), yt[b]).backward()
            opt.step()
    net.eval()
    out = []
    with torch.no_grad():
        for X in X_list:
            out.append(torch.softmax(net(_prep(X)), 1)[:, 1].numpy())
    return out
