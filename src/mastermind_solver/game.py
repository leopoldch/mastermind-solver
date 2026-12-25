"""Mastermind game engine: codes, feedback and game flow."""

import random
from collections import Counter
from dataclasses import dataclass, field
from itertools import product

Code = tuple[int, ...]


@dataclass(frozen=True)
class Feedback:
    """The codemaker's answer to a guess."""

    exact: int  # right color, right position
    partial: int  # right color, wrong position


def score(guess: Code, secret: Code) -> Feedback:
    exact = sum(g == s for g, s in zip(guess, secret, strict=True))
    common = sum((Counter(guess) & Counter(secret)).values())
    return Feedback(exact=exact, partial=common - exact)


def all_codes(length: int, colors: int) -> list[Code]:
    return list(product(range(colors), repeat=length))


@dataclass
class Game:
    """A game: a secret code and the history of guesses."""

    length: int = 5
    colors: int = 8
    max_turns: int = 12
    secret: Code | None = None
    history: list[tuple[Code, Feedback]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.secret is None:
            self.secret = tuple(random.randrange(self.colors) for _ in range(self.length))
        self._check(self.secret)

    def _check(self, code: Code) -> None:
        if len(code) != self.length or any(not 0 <= c < self.colors for c in code):
            raise ValueError(f"invalid code: {code}")

    @property
    def won(self) -> bool:
        return bool(self.history) and self.history[-1][1].exact == self.length

    @property
    def over(self) -> bool:
        return self.won or len(self.history) >= self.max_turns

    def play(self, guess: Code) -> Feedback:
        if self.over:
            raise RuntimeError("the game is over")
        self._check(guess)
        feedback = score(guess, self.secret)
        self.history.append((guess, feedback))
        return feedback
