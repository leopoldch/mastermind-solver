"""Terminal rendering of a game."""

from mastermind_solver.game import Code, Feedback

_ANSI = [196, 40, 33, 226, 208, 129, 51, 213, 255, 244]
_RESET = "\x1b[0m"


def render_code(code: Code) -> str:
    return " ".join(f"\x1b[38;5;{_ANSI[c % len(_ANSI)]}m●{_RESET}" for c in code)


def render_feedback(feedback: Feedback, length: int) -> str:
    empty = length - feedback.exact - feedback.partial
    return "●" * feedback.exact + "○" * feedback.partial + "·" * empty


def render_turn(turn: int, guess: Code, feedback: Feedback, remaining: int) -> str:
    pegs = render_feedback(feedback, len(guess))
    return f"{turn:>2}  {render_code(guess)}   {pegs}   {remaining} possible code(s)"
