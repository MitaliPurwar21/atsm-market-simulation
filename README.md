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
- Training runs on a laptop CPU or on UMD's Zaratan cluster.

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

Train the three conditions on a laptop. The script can be interrupted and
started again; it continues from the latest checkpoint.

```bash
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

## Results

First laptop runs: 1,000 iterations per condition, one training seed (42),
evaluated on ten held-out episodes of 1,000 steps per market. Values are mean
Sharpe ratios. The nine stress scenarios are averaged.

| Strategy | Normal market | Stress scenarios |
|---|---|---|
| Buy and hold | 3.03 | -0.04 |
| Equal weight | 1.53 | -0.10 |
| Student, random teacher | 1.33 | -0.11 |
| Student, no teacher | 1.04 | -0.02 |
| Student, learned teacher | 0.46 | -0.13 |

These numbers do not show which teacher is better, for three reasons:

- **Price impact dominates the normal market.** A strategy with a capital of one
  million moves the shallow order books by buying. The first asset stays flat
  when the strategy holds cash, but rises by 90 percent on average when it buys
  the equal-weight portfolio, even with zero drift. With a capital of 10,000 this
  disappears and the Sharpe ratio of equal weight falls from 1.95 to 0.44 (means
  of five episodes). The ranking therefore largely reflects how strongly a
  strategy pushes up this asset.
- **The students stopped using their inputs.** The policies trained with the
  learned teacher and without a teacher were constant, and their value estimates
  did not respond to the market either. In short tests, this happened within the
  first ten PPO iterations on raw observations and did not happen on normalized
  observations. The network now normalizes its inputs; the runs above were made
  before this change.
- There is only one training seed.

Tables for all strategies are in `docs/results/laptop-seed42`. Reproduce them with
`python scripts/evaluate.py --config configs/mac.yaml --checkpoints checkpoints --num-seeds 10`.

## Limitations

- Prices of assets with a market maker follow the order flow of the agents and
  can move far from the fundamental price process, by 30 percent or more within
  500 steps in test episodes. Results describe this simulator, not real markets.
- Order books are shallow relative to the student's capital of one million.
  Building an equal-weight portfolio takes several hundred steps.
- During training, the no-teacher condition uses a small fixed population of two
  market makers and three noise traders.
- Sharpe ratios vary strongly between episodes, so conclusions need several
  training seeds.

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
