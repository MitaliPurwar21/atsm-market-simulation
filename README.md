# Adversarial Teacher-Student Market Simulation (ATSM)

ATSM trains a portfolio agent in a simulated market whose conditions are chosen
by a second agent, the teacher. The question is whether a learned curriculum of
market conditions produces a better and more robust portfolio agent than a fixed
market or randomly chosen markets.

| Layer | Component | Role |
|---|---|---|
| 4 | Teacher | Chooses 27 market parameters per episode (agent counts, volatility, correlations, regime, shocks). Rewarded for markets slightly beyond the student's current ability. |
| 3 | Student | Transformer and LSTM policy (4.0 million parameters) that allocates capital across five assets and cash. Trained with PPO on a differential Sharpe ratio reward. |
| 2 | Agent population | Market makers, momentum, mean-reversion, institutional, noise and manipulative traders, all rule-based. |
| 1 | Market | Five correlated assets with limit order books, bull/bear/crisis regimes and shocks. One CPU implementation and one that runs many markets in parallel on a GPU. |

Developed by Mitali Purwar and Adarsh Tiwari, building on an earlier course
project (see [Acknowledgments](#acknowledgments)).

## What this version adds

- The evaluation runs every strategy in the live market. Previously, portfolio
  values came from a synthetic series that did not depend on the strategy, so
  all strategies received the same score.
- Trained students are loaded from their checkpoints. Previously, they were
  represented by an equal-weight placeholder.
- The three training conditions share one configuration and differ only in the
  teacher. Previously, the ablation configurations used other episode lengths,
  agent populations and PPO settings.
- Significance tests treat the training seed, not the evaluation episode, as the
  unit of analysis, and evaluation seeds are separate from training seeds.
- Checkpoints are written atomically and include the teacher's configuration
  embedding, so that a resumed run continues with the same teacher inputs.
- Traded prices follow the fundamental price, and strategies are small enough not
  to move the market with their own orders.
- Training runs on a laptop CPU. Scripts for UMD's Zaratan cluster are prepared.

## Installation

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/unit tests/integration
```

Optional extras: `bayesian` (Bayesian optimization teacher and posterior
comparison), `tracking` (Weights & Biases), `data` (Binance download).

## Usage

Check the installation with a run of a few minutes:

```bash
python scripts/train.py --config configs/smoke_test.yaml --device cpu
```

Check the market, then train the three conditions on a laptop. The script can be interrupted and
started again; it continues from the latest checkpoint.

```bash
python scripts/check_market.py --config configs/mac.yaml
bash scripts/run_mac.sh
SEEDS="42 123 456" ITERATIONS=1000 bash scripts/run_mac.sh
```

Compare the trained students with eleven baselines in the normal market and nine
stress scenarios, then plot the results:

```bash
python scripts/evaluate.py --config configs/mac.yaml --checkpoints checkpoints --workers 4
python scripts/visualize.py --results results --runs checkpoints
```

For GPU training, see [docs/ZARATAN.md](docs/ZARATAN.md).

## Market validation

`scripts/check_market.py` tests the simulator before any training. Results of the
current market (five episodes of 1,000 steps):

| Check | Result |
|---|---|
| Traded prices follow the fundamental price | Mean gap of 0.3 to 0.8 percent on all assets, including a permanent crisis |
| Equal weight loses money in a permanent crisis | -11.7 percent on average |
| Buying barely moves prices without drift | 0.05 percent or less |
| Holding cash earns exactly zero | Yes |

A simple rule that invests only in bull regimes reaches a Sharpe ratio of 1.06,
compared with 0.20 for equal weight (twelve episodes). The observations therefore
contain information that a student can use.

## Results

One student was trained without a teacher in the current market (1,000 iterations,
seed 42) and evaluated on 20 held-out episodes of 1,000 steps:

| Strategy | Sharpe ratio | Return | Maximum drawdown |
|---|---|---|---|
| Rule that invests only in bull regimes | 1.16 | 9.6 % | 1.7 % |
| Equal weight | 0.44 | 3.8 % | 6.3 % |
| Buy and hold | 0.42 | 3.7 % | 6.4 % |
| Student, no teacher | 0.41 | 4.1 % | 5.4 % |

The student does not beat equal weight (difference -0.03, 95 % confidence interval
-0.11 to 0.05). It varies its weights over time, but holds a similar share of cash
in bull and bear regimes, although the regime is part of its observation. Training
Sharpe ratios did not improve between the first and the last iterations. The
teacher conditions will be trained once the student learns to use this signal.
Data: `docs/results/no-teacher-seed42`.

The first laptop runs, in `docs/results/laptop-seed42` (commit 5aa2ab2), are kept
for reference but do not say which teacher is better. They led to the following
corrections:

- **Price impact.** With a capital of one million, strategies moved the order books
  by buying. One asset rose by 90 percent on average when a strategy bought an
  equal-weight portfolio, even with zero drift. The ranking largely reflected how
  strongly a strategy pushed up this asset. The capital is now 10,000.
- **Prices without a link to fundamentals.** Market makers quoted around the book's
  own mid-price, and two assets had no market maker.
- **Students that ignored their inputs.** Two of three policies were constant.
  Observations are now normalized.
- **Different starting conditions.** The no-teacher condition trained with a smaller
  agent population than the others.

## Limitations

- In extreme agent populations chosen by a teacher, the traded price of single
  assets can still deviate by several percent from the fundamental price (up to 6
  percent on average over an episode in 24 random markets).
- Frequent trading is cheap: a strategy with random weights trades 30 times as much
  as equal weight without a lower Sharpe ratio, because its limit orders often meet
  favorably priced orders.
- The improvement term of the teacher reward still grows when a market is easy, not
  only when the student gets better.
- Sharpe ratios vary strongly between episodes, so conclusions need several
  training seeds.
- The GPU market has not been updated with these corrections and is disabled.

## Repository layout

| Path | Contents |
|---|---|
| `atsm/envs` | Order books, price process, CPU and GPU market environments |
| `atsm/agents` | Agent population, student and teacher |
| `atsm/training` | PPO, imitation learning, teacher-student loop, checkpoints |
| `atsm/evaluation` | Metrics, baselines, stress scenarios, statistical tests |
| `configs` | Experiment configurations |
| `scripts` | Training, evaluation and figures; `scripts/zaratan` for the cluster |
| `docs` | Cluster guide, design decisions, and records of the original project in `docs/history` |

## Acknowledgments

This project builds on the simulator, agents and training algorithm of an
[earlier course project](https://github.com/heyy-ishan/Adversial-teacher-student-Market-Simulation)
at NYU (Spring 2026), of which Adarsh Tiwari was a co-author.

## License

The original project declares the MIT license in `pyproject.toml`.
