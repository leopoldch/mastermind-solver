import pytest

from mastermind_solver.game import Feedback, Game, all_codes, score


@pytest.mark.parametrize(
    ("guess", "secret", "expected"),
    [
        ((0, 1, 2, 3, 4), (0, 1, 2, 3, 4), Feedback(5, 0)),
        ((0, 1, 2, 3, 4), (4, 0, 1, 2, 3), Feedback(0, 5)),
        ((0, 0, 0, 0, 0), (1, 1, 1, 1, 1), Feedback(0, 0)),
        # Duplicates are not counted twice.
        ((0, 0, 1, 1, 2), (0, 1, 0, 3, 3), Feedback(1, 2)),
        ((0, 0, 0, 1, 1), (1, 1, 0, 0, 2), Feedback(1, 3)),
        ((0, 0, 0, 0, 1), (0, 2, 2, 2, 2), Feedback(1, 0)),
    ],
)
def test_score(guess, secret, expected):
    assert score(guess, secret) == expected


def test_score_is_symmetric():
    codes = all_codes(3, 3)
    assert all(score(a, b) == score(b, a) for a in codes for b in codes)


def test_all_codes_count():
    assert len(all_codes(5, 8)) == 8**5


def test_game_is_won_on_secret():
    game = Game(secret=(0, 1, 2, 3, 4))
    assert game.play((4, 3, 2, 1, 0)) == Feedback(1, 4)
    assert not game.over
    assert game.play((0, 1, 2, 3, 4)) == Feedback(5, 0)
    assert game.won and game.over
    with pytest.raises(RuntimeError):
        game.play((0, 0, 0, 0, 0))


def test_game_rejects_invalid_guess():
    game = Game(length=5, colors=8)
    with pytest.raises(ValueError):
        game.play((0, 1, 2))
    with pytest.raises(ValueError):
        game.play((0, 1, 2, 3, 8))


def test_game_ends_after_max_turns():
    game = Game(max_turns=2, secret=(0, 0, 0, 0, 0))
    game.play((1, 1, 1, 1, 1))
    game.play((1, 1, 1, 1, 1))
    assert game.over and not game.won
