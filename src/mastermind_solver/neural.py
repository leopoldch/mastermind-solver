"""Neural solver: a network predicts the turns left from the number of codes left."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from mastermind_solver.solver import Solver

DEFAULT_MODEL = Path("models/value_net.pt")


class ValueNet(nn.Module):
    """Small perceptron: log of the number of codes left -> turns left."""

    def __init__(self, hidden: tuple[int, ...] = (16,)) -> None:
        super().__init__()
        self.hidden = tuple(hidden)
        layers: list[nn.Module] = []
        width = 1
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.Tanh()]
            width = size
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def features(n_candidates: np.ndarray, n_codes: int) -> torch.Tensor:
    scaled = np.log2(n_candidates) / np.log2(n_codes)
    return torch.as_tensor(scaled, dtype=torch.float32).unsqueeze(-1)


class NeuralSolver(Solver):
    """Plays the guess that minimizes the turns left predicted by the network."""

    def __init__(self, net: ValueNet, length: int = 5, colors: int = 8, **kwargs) -> None:
        super().__init__(length, colors, **kwargs)
        self.net = net
        self.refresh()

    def refresh(self) -> None:
        """Recomputes the value of every possible number of codes left."""
        n_codes = len(self._all)
        with torch.no_grad():
            values = self.net(features(np.arange(1, n_codes + 1), n_codes)).numpy()
        self._values = np.concatenate([[0.0], values])
        self.forget()

    def scores(self, counts: np.ndarray) -> np.ndarray:
        costs = counts * self._values[counts]
        costs[:, self.win_id] = 0
        return -(1 + costs.sum(axis=1) / len(self.candidates))


def save(net: ValueNet, length: int, colors: int, path: Path = DEFAULT_MODEL) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "hidden": net.hidden,
        "length": length,
        "colors": colors,
        "weights": net.state_dict(),
    }
    torch.save(checkpoint, path)


def load(path: Path = DEFAULT_MODEL) -> NeuralSolver:
    checkpoint = torch.load(path)
    net = ValueNet(checkpoint["hidden"])
    net.load_state_dict(checkpoint["weights"])
    return NeuralSolver(net, checkpoint["length"], checkpoint["colors"])
