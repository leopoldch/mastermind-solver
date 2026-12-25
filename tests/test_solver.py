import numpy as np

from mastermind_solver.cli import solve
from mastermind_solver.game import Game, all_codes, score
from mastermind_solver.solver import EntropySolver, feedback_ids, opening_codes


def test_feedback_ids_match_reference_score():
    codes = all_codes(3, 4)
    array = np.array(codes, dtype=np.int8)
    ids = feedback_ids(array, array, colors=4)
    for i, guess in enumerate(codes):
        for j, secret in enumerate(codes):
            feedback = score(guess, secret)
            assert ids[i, j] == feedback.exact * 4 + feedback.partial


def test_opening_codes():
    assert opening_codes(5, 8) == [
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 1),
        (0, 0, 0, 1, 1),
        (0, 0, 0, 1, 2),
        (0, 0, 1, 1, 2),
        (0, 0, 1, 2, 3),
        (0, 1, 2, 3, 4),
    ]
    assert opening_codes(3, 2) == [(0, 0, 0), (0, 0, 1)]


def test_update_keeps_only_consistent_codes():
    solver = EntropySolver(length=3, colors=4)
    guess, secret = (0, 0, 1), (1, 0, 2)
    feedback = score(guess, secret)
    solver.update(guess, feedback)
    expected = [c for c in all_codes(3, 4) if score(guess, c) == feedback]
    assert [tuple(c) for c in solver.candidates.tolist()] == expected


def test_solver_wins_every_classic_game():
    solver = EntropySolver(length=4, colors=6)
    turns = [solve(Game(4, 6, secret=secret), solver) for secret in all_codes(4, 6)]
    assert max(turns) <= 6
    assert sum(turns) / len(turns) < 4.5
