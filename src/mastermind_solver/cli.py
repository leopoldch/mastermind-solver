"""Command line: train the network, watch a solver play, measure its performance."""

import argparse
import random
import time
from collections import Counter
from pathlib import Path

from mastermind_solver import neural
from mastermind_solver.game import Game
from mastermind_solver.render import render_code, render_turn
from mastermind_solver.solver import EntropySolver, Solver
from mastermind_solver.train import train


def solve(game: Game, solver: Solver, show: bool = False) -> int:
    solver.reset()
    while not game.over:
        guess = solver.next_guess()
        feedback = game.play(guess)
        solver.update(guess, feedback)
        if show:
            print(render_turn(len(game.history), guess, feedback, len(solver.candidates)))
    return len(game.history)


def make_solver(args: argparse.Namespace) -> Solver:
    if args.solver == "entropy":
        return EntropySolver(args.length, args.colors)
    solver = neural.load(args.model)
    if (solver.length, solver.colors) != (args.length, args.colors):
        raise SystemExit(
            f"This model was trained for {solver.length} positions and {solver.colors} colors."
        )
    return solver


def play(args: argparse.Namespace) -> None:
    secret = tuple(int(c) for c in args.secret.split(",")) if args.secret else None
    game = Game(args.length, args.colors, args.max_turns, secret)
    print(f"Secret  {render_code(game.secret)}\n")
    solve(game, make_solver(args), show=True)
    print(f"\n{'Won' if game.won else 'Lost'} in {len(game.history)} turn(s).")


def evaluate(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    solver = make_solver(args)
    start = time.perf_counter()
    turns = [
        solve(Game(args.length, args.colors, args.max_turns), solver) for _ in range(args.games)
    ]
    elapsed = time.perf_counter() - start
    print(f"{args.games} games in {elapsed:.1f} s")
    print(f"Average: {sum(turns) / len(turns):.3f} turns, worst case: {max(turns)}")
    for n, count in sorted(Counter(turns).items()):
        print(f"  {n} turns: {count}")


def run_training(args: argparse.Namespace) -> None:
    hidden = tuple(int(size) for size in args.hidden.split(","))
    net = train(args.length, args.colors, hidden, args.iterations, args.games, seed=args.seed)
    neural.save(net, args.length, args.colors, args.model)
    print(f"Model saved to {args.model}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="mastermind-solver")
    parser.add_argument("--length", type=int, default=5, help="number of positions")
    parser.add_argument("--colors", type=int, default=8, help="number of colors")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--solver", choices=["entropy", "neural"], default="entropy")
    parser.add_argument("--model", type=Path, default=neural.DEFAULT_MODEL)
    commands = parser.add_subparsers(required=True)

    play_parser = commands.add_parser("play", help="show a game played by the solver")
    play_parser.add_argument("--secret", help="secret code, e.g. 0,3,3,7,1 (random otherwise)")
    play_parser.set_defaults(run=play)

    eval_parser = commands.add_parser("eval", help="measure the average number of turns")
    eval_parser.add_argument("--games", type=int, default=200)
    eval_parser.add_argument("--seed", type=int, default=0)
    eval_parser.set_defaults(run=evaluate)

    train_parser = commands.add_parser(
        "train", help="train the network with reinforcement learning"
    )
    train_parser.add_argument("--hidden", default="16", help="layer sizes, e.g. 16 or 32,32")
    train_parser.add_argument("--iterations", type=int, default=20)
    train_parser.add_argument("--games", type=int, default=300, help="games per iteration")
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.set_defaults(run=run_training)

    args = parser.parse_args()
    args.run(args)
