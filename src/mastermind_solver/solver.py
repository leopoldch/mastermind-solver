"""Solvers that eliminate the codes inconsistent with the feedback."""

import numpy as np

from mastermind_solver.game import Code, Feedback, all_codes

_CHUNK_CELLS = 20_000_000


def color_counts(codes: np.ndarray, colors: int) -> np.ndarray:
    return (codes[:, :, None] == np.arange(colors)).sum(axis=1).astype(np.int8)


def feedback_ids(guesses: np.ndarray, secrets: np.ndarray, colors: int) -> np.ndarray:
    """Feedback of each guess against each secret, encoded ``exact * (length + 1) + partial``."""
    length = guesses.shape[1]
    exact = (guesses[:, None, :] == secrets[None, :, :]).sum(axis=2)
    guess_counts = color_counts(guesses, colors)
    secret_counts = color_counts(secrets, colors)
    common = np.minimum(guess_counts[:, None, :], secret_counts[None, :, :]).sum(axis=2)
    return exact * (length + 1) + (common - exact)


def opening_codes(length: int, colors: int) -> list[Code]:
    """One representative per family of equivalent openings (e.g. 0-0-1-1-2)."""

    def partitions(remaining: int, largest: int, parts: int) -> list[list[int]]:
        if remaining == 0:
            return [[]]
        if parts == 0:
            return []
        return [
            [size, *rest]
            for size in range(min(remaining, largest), 0, -1)
            for rest in partitions(remaining - size, size, parts - 1)
        ]

    return [
        tuple(color for color, size in enumerate(sizes) for _ in range(size))
        for sizes in partitions(length, length, colors)
    ]


class Solver:
    """Keeps the codes still possible; subclasses rate guesses with ``scores``."""

    def __init__(
        self, length: int = 5, colors: int = 8, max_guesses: int = 3000, seed: int = 0
    ) -> None:
        self.length = length
        self.colors = colors
        self.max_guesses = max_guesses
        self.n_feedbacks = (length + 1) ** 2
        self.win_id = length * (length + 1)
        self._rng = np.random.default_rng(seed)
        self._all = np.array(all_codes(length, colors), dtype=np.int8)
        # Guess already chosen for each history seen so far.
        self._tree: dict[tuple, Code] = {}
        self.reset()

    def reset(self) -> None:
        self.candidates = self._all
        self._history: tuple = ()

    def forget(self) -> None:
        self._tree.clear()

    def partition_counts(self, guesses: np.ndarray) -> np.ndarray:
        """For each guess, the number of candidates left for each possible feedback."""
        chunk = max(1, _CHUNK_CELLS // (len(self.candidates) * self.colors))
        blocks = []
        for start in range(0, len(guesses), chunk):
            ids = feedback_ids(guesses[start : start + chunk], self.candidates, self.colors)
            rows = np.arange(len(ids))[:, None]
            flat = (ids + rows * self.n_feedbacks).ravel()
            counts = np.bincount(flat, minlength=len(ids) * self.n_feedbacks)
            blocks.append(counts.reshape(len(ids), self.n_feedbacks))
        return np.concatenate(blocks)

    def scores(self, counts: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _pool(self) -> np.ndarray:
        if not self._history:
            return np.array(opening_codes(self.length, self.colors), dtype=np.int8)
        if len(self.candidates) > self.max_guesses:
            picked = self._rng.choice(len(self.candidates), self.max_guesses, replace=False)
            return self.candidates[np.sort(picked)]
        return self.candidates

    def next_guess(self) -> Code:
        if self._history not in self._tree:
            pool = self._pool()
            best = 0 if len(pool) <= 2 else np.argmax(self.scores(self.partition_counts(pool)))
            self._tree[self._history] = tuple(int(c) for c in pool[best])
        return self._tree[self._history]

    def update(self, guess: Code, feedback: Feedback) -> None:
        ids = feedback_ids(np.array([guess], dtype=np.int8), self.candidates, self.colors)[0]
        target = feedback.exact * (self.length + 1) + feedback.partial
        self.candidates = self.candidates[ids == target]
        self._history = (*self._history, (guess, feedback))


class EntropySolver(Solver):
    """Plays the guess whose feedback carries the most information (in bits)."""

    def scores(self, counts: np.ndarray) -> np.ndarray:
        probs = counts / len(self.candidates)
        logs = np.log2(probs, out=np.zeros_like(probs), where=probs > 0)
        return -(probs * logs).sum(axis=1)
