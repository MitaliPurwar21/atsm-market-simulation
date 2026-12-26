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

## Origin

This repository is a fork of
[heyy-ishan/Adversial-teacher-student-Market-Simulation](https://github.com/heyy-ishan/Adversial-teacher-student-Market-Simulation),
a course project by Ishan Gupta, Adarsh Tiwari, Arman Samayam and Sanvi Jagtap
(DS-GA 3001 Reinforcement Learning, NYU, Spring 2026). The market simulator, the
agents and the training algorithm are their work.

Changes in this fork, maintained by Mitali Purwar:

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

No results have been produced with the corrected evaluation yet.

The original project reported the following Sharpe ratios, averaged over the last
100 training iterations (CPU, one seed):

| Condition | 1,000 iterations | 5,000 iterations |
|---|---|---|
| Learned teacher | +0.597 | +1.154 |
| No teacher | +0.453 | +0.609 |
| Random teacher | -0.237 | -0.171 |

These are training scores. Each condition was measured in its own markets, and
the learned teacher chose the markets it was measured in. They therefore do not
show which student is better; that requires the evaluation on identical markets
described above.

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

## License

The original project declares the MIT license in `pyproject.toml`.
