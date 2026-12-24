"""Autoencoder detector: score = mean squared reconstruction error.

A small neural network squeezes each window through a narrow bottleneck and
rebuilds it. Trained on normal operation only, it rebuilds normal windows well
and unusual ones badly, so a large error means anomalous.

Layout, for d features, hidden width 64 and bottleneck b:

    hidden_layers = 1:   d - 64 - b - 64 - d
    hidden_layers = 2:   d - 64 - 64 - b - 64 - 64 - d

Same interface as the detectors in detectors.py, except that ``fit`` also
takes the normal validation windows, which decide when training stops.
"""
from __future__ import annotations

import copy

import numpy as np
import torch


class AutoencoderDetector:
    """Trained with Adam in batches of 256.

    Training stops when the mean error on the normal validation windows has
    not improved for ``patience`` epochs, or at ``max_epochs``. The weights
    from the best epoch are kept.

    ``seed`` fixes the starting weights and the batch order. ``threads`` is
    fixed because the number of threads can change the last digits.
    """

    name = "autoencoder"

    def __init__(self, bottleneck: int, hidden_layers: int, seed: int, hidden_width: int = 64,
                 learning_rate: float = 0.001, patience: int = 10, max_epochs: int = 200,
                 batch_size: int = 256, threads: int = 8):
        self.bottleneck, self.hidden_layers, self.seed = int(bottleneck), int(hidden_layers), int(seed)
        self.hidden_width, self.learning_rate = int(hidden_width), float(learning_rate)
        self.patience, self.max_epochs = int(patience), int(max_epochs)
        self.batch_size, self.threads = int(batch_size), int(threads)
        self.model = None
        self.history: list[float] = []          # validation loss after each epoch
        self.best_epoch = 0

    def _build(self, d: int) -> torch.nn.Sequential:
        sizes = [d] + [self.hidden_width] * self.hidden_layers + [self.bottleneck]
        sizes += sizes[-2::-1]                  # mirror the encoder
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        return torch.nn.Sequential(*layers[:-1])        # no activation on the output

    def fit(self, X: np.ndarray, X_stop: np.ndarray) -> "AutoencoderDetector":
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        data = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.model = self._build(data.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        best, best_state, self.history, self.best_epoch = float("inf"), None, [], 0
        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            for idx in torch.randperm(len(data)).split(self.batch_size):
                batch = data[idx]
                loss = ((self.model(batch) - batch) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            current = float(self.score(X_stop).mean())
            if not np.isfinite(current):
                raise RuntimeError(f"training diverged at epoch {epoch}")
            self.history.append(current)
            if current < best:
                best, self.best_epoch = current, epoch
                best_state = copy.deepcopy(self.model.state_dict())
            elif epoch - self.best_epoch >= self.patience:
                break
        self.model.load_state_dict(best_state)
        return self

    def score(self, X: np.ndarray, chunk: int = 50_000) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("fit the detector first")
        self.model.eval()
        X, out = np.asarray(X), []
        with torch.no_grad():
            for i in range(0, len(X), chunk):
                x = torch.tensor(X[i:i + chunk], dtype=torch.float32)
                out.append(((self.model(x) - x) ** 2).mean(dim=1).numpy().astype(float))
        return np.concatenate(out)

    @property
    def complexity(self) -> int:
        """Number of trainable weights."""
        return sum(p.numel() for p in self.model.parameters())

    def settings(self) -> dict:
        return {"bottleneck": self.bottleneck, "hidden_layers": self.hidden_layers, "seed": self.seed,
                "epochs_run": len(self.history), "best_epoch": self.best_epoch,
                "best_validation_loss": min(self.history) if self.history else None}
