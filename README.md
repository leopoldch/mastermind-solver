# mastermind-solver

An AI that plays Mastermind: on every turn it picks the combination that eliminates the most possible codes.

![A game played by the AI](docs/game.svg)

## The game

A secret code of 5 pegs is drawn from 8 colors, repeats allowed: 32,768 possible codes. After each guess, the game answers with key pegs:

- one black peg for each peg of the right color in the right position;
- one white peg for each peg of the right color in the wrong position.

The key pegs do not say which peg they refer to. The whole game is about getting the most out of them.

## How the AI plays

It keeps the list of every code still consistent with the feedback received so far. Before playing, it simulates each guess against each remaining code and looks at how the possible answers would split that list. A good guess cuts it into many small pieces: whatever the answer, few codes will be left.

Two ways of rating a guess are available:

- **Entropy**: a fixed formula that measures the information carried by the answer.
- **Neural network**: a 49-parameter network trained with reinforcement learning. It plays thousands of games against the game engine and learns to predict how many turns are left given the number of codes still possible. The AI then plays the guess that leaves the fewest turns to expect.

## Results

![Distribution of the number of turns](docs/turns.svg)

Average number of turns to find the code:

| Strategy | 5 positions, 8 colors | 4 positions, 6 colors |
|---|---|---|
| Neural network | 5.56 | 4.46 |
| Entropy | 5.57 | 4.47 |
| Random consistent code | 5.79 | 4.66 |
| Best known strategy | ≈ 5.49 | 4.34 |

The 5×8 column is measured over 2,000 random games, the 4×6 column over all 1,296 codes. The network and entropy are tied: by playing, the network found on its own a rating equivalent to the formula.

## Try it

You need [uv](https://docs.astral.sh/uv/).

```sh
uv sync

# Watch the AI play in the terminal
uv run mastermind-solver play
uv run mastermind-solver play --secret 0,3,3,7,1
uv run mastermind-solver --solver neural play

# Measure the average number of turns
uv run mastermind-solver eval --games 2000
uv run mastermind-solver --solver neural eval --games 2000

# Retrain the network (about 2 minutes, no display)
uv run mastermind-solver train --iterations 25 --games 400
```

The `--solver`, `--length` and `--colors` options go before the command. The trained network is provided in `models/value_net.pt`.

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format .
```
