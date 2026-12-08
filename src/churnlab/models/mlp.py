"""A small PyTorch feed-forward network with a scikit-learn-style interface.

Included as a fair comparison: published benchmarks (Grinsztajn et al., NeurIPS 2022)
find tree ensembles usually beat neural networks on medium-sized tabular data. Reporting
that honestly is part of the model comparison.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        hidden=(64, 32),
        dropout=0.2,
        lr=1e-3,
        epochs=8,
        batch_size=2048,
        weight_decay=1e-5,
        random_state=42,
    ):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.random_state = random_state

    def _build(self, n_in: int):
        import torch.nn as nn

        layers, d = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.net_ = self._build(X.shape[1])
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        self.net_.train()
        for _ in range(self.epochs):
            idx = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                b = torch.from_numpy(idx[start : start + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch

        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).squeeze(1).numpy()
        p = 1 / (1 + np.exp(-logits))
        return np.column_stack([1 - p, p])
