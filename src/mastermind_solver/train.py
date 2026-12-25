"""Reinforcement learning: the network plays, then learns from the games it played."""

import random

import numpy as np
import torch

from mastermind_solver.game import Game
from mastermind_solver.neural import NeuralSolver, ValueNet, features


def play_episode(solver: NeuralSolver, game: Game) -> list[tuple[int, int]]:
    """Returns (codes left, actual turns left) for each position of the game."""
    solver.reset()
    sizes = []
    while not game.won:
        sizes.append(len(solver.candidates))
        guess = solver.next_guess()
        solver.update(guess, game.play(guess))
    total = len(game.history)
    return [(size, total - turn) for turn, size in enumerate(sizes)]


def fit(
    net: ValueNet, samples: list[tuple[int, int]], n_codes: int, steps: int, lr: float
) -> float:
    sizes, targets = zip(*samples, strict=True)
    inputs = features(np.array(sizes), n_codes)
    targets = torch.tensor(targets, dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = torch.nn.functional.mse_loss(net(inputs), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def train(
    length: int = 5,
    colors: int = 8,
    hidden: tuple[int, ...] = (16,),
    iterations: int = 20,
    games: int = 300,
    memory: int = 5,
    steps: int = 300,
    lr: float = 0.01,
    seed: int = 0,
) -> ValueNet:
    random.seed(seed)
    torch.manual_seed(seed)
    net = ValueNet(hidden)
    solver = NeuralSolver(net, length, colors, seed=seed)
    n_codes = colors**length
    batches: list[list[tuple[int, int]]] = []
    for iteration in range(1, iterations + 1):
        batch, turns = [], []
        for _ in range(games):
            episode = play_episode(solver, Game(length, colors, max_turns=n_codes))
            batch += episode
            turns.append(len(episode))
        batches = [*batches, batch][-memory:]
        loss = fit(net, [s for b in batches for s in b], n_codes, steps, lr)
        solver.refresh()
        mean = sum(turns) / len(turns)
        print(f"iteration {iteration:>3}  average {mean:.3f} turns  loss {loss:.3f}", flush=True)
    return net
