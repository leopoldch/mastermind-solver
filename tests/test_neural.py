from mastermind_solver import neural
from mastermind_solver.cli import solve
from mastermind_solver.game import Game, all_codes
from mastermind_solver.neural import NeuralSolver, ValueNet
from mastermind_solver.train import play_episode, train


def test_untrained_solver_still_wins():
    solver = NeuralSolver(ValueNet(), length=3, colors=4)
    turns = [solve(Game(3, 4, max_turns=64, secret=s), solver) for s in all_codes(3, 4)]
    assert max(turns) <= 64


def test_episode_targets_count_down_to_one():
    solver = NeuralSolver(ValueNet(), length=3, colors=4)
    episode = play_episode(solver, Game(3, 4, max_turns=64, secret=(1, 0, 2)))
    assert episode[0][0] == 64
    assert [remaining for _, remaining in episode] == list(range(len(episode), 0, -1))


def test_training_learns_and_model_round_trips(tmp_path):
    net = train(length=3, colors=4, iterations=4, games=100)
    solver = NeuralSolver(net, length=3, colors=4)
    turns = [solve(Game(3, 4, secret=s), solver) for s in all_codes(3, 4)]
    assert sum(turns) / len(turns) < 3.6

    path = tmp_path / "net.pt"
    neural.save(net, 3, 4, path)
    loaded = neural.load(path)
    assert (loaded.length, loaded.colors) == (3, 4)
    assert (loaded._values == solver._values).all()
