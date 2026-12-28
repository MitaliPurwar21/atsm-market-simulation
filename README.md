# Adversarial Teacher-Student Market Simulation (ATSM)

ATSM trains a portfolio agent in a simulated market whose conditions are chosen
by a second agent, the teacher. The question is whether a learned curriculum of
market conditions produces a better and more robust portfolio agent than a fixed
market or randomly chosen markets.

| Layer | Component | Role |
|---|---|---|
| 4 | Teacher | Chooses 27 market parameters per episode (agent counts, volatility, correlations, regime, shocks). Rewarded for markets slightly beyond the student's current ability. |
| 3 | Student | Transformer and LSTM policy (4.0 million parameters) that allocates capital across five assets and cash. Trained by gradient ascent on the Sharpe ratio of its episodes. |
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
  to move the market with their own orders. Orders are filled at once and pay the
  bid-ask spread.
- The student is trained directly on the Sharpe ratio instead of with PPO, and the
  teacher's reward measures the student's progress on fixed reference markets
  (see [Method](#method)).
- Training runs on a laptop CPU. Scripts for UMD's Zaratan cluster are prepared.

## Method

**Student.** The student's capital is too small to move prices, so the return of any
portfolio at the same prices is known. The Sharpe ratio of an episode is therefore a
differentiable function of the student's weights and is maximized by gradient ascent,
following Moody and Saffell (2001), "Learning to Trade via Direct Reinforcement".
Weight limits and fees are part of the calculation. Each update averages the newest
episode and three of the last 32, and gradients are clipped at a norm of 0.05. With
a norm of 0.5, the policy collapsed into a constant output in three of four short tests
on teacher markets; with 0.05, in none of four. Full training runs can still break down
(see [Results](#results)).
Returns are taken from the fundamental price; the evaluation uses traded prices.

**Teacher.** The teacher is trained with PPO. It is rewarded for the student's
progress, for markets slightly beyond the student's ability, and for variety.
Progress is the change of the student's Sharpe ratio on eight fixed episodes of the
base market. In the markets the teacher selects, the Sharpe ratio would also rise
when the teacher picks easier ones.

**Conditions.** All conditions start with the same warm-up in the base market. It ends
when the student's Sharpe ratio on the reference episodes exceeds that of equal
weight by 0.3. Training then continues with the learned teacher, with random markets,
or in the base market. Base market episodes start in a regime drawn from the
long-run shares of the regimes (47 percent bull, 40 percent bear, 13 percent crisis).

Training, reference and evaluation episodes use separate seeds.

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
SEEDS="42 123 456" ITERATIONS=600 bash scripts/run_mac.sh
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
| Traded prices follow the fundamental price | Mean gap of 0.01 percent or less on all assets, including a permanent crisis |
| Equal weight loses money in a permanent crisis | -12.2 percent on average |
| Buying barely moves prices without drift | 0.01 percent or less |
| Holding cash earns exactly zero | Yes |

A simple rule that invests only in bull regimes reaches a Sharpe ratio of 2.27,
compared with 0.83 for equal weight (20 episodes). The observations therefore contain
information that a student can use. Trading at random loses about half of the capital
to fees and spreads.

## Results

> The results below were obtained before the order execution was corrected (commit
> 4c513f2). The three conditions are being trained and evaluated again.

**In the normal market, the students clearly beat all baselines. There is no evidence that
a learned teacher helps.** Each condition was trained with three seeds for 600 iterations.
Every student was evaluated on 20 held-out episodes of 1,000 steps in the normal market
and in each of nine stress scenarios (mean Sharpe ratios):

| Strategy | Normal market | Per training seed (42, 123, 456) | Six stress scenarios | Three manipulator scenarios* |
|---|---|---|---|---|
| Student, no teacher | 1.15 | 1.15, 1.14, 1.15 | 0.24 | 0.63 |
| Student, random markets | 1.13 | 1.15, 1.14, 1.08 | 0.28 | 0.63 |
| Student, learned teacher | 0.83 | 1.11, 0.78, 0.58 | 0.16 | 0.45 |
| Equal weight | 0.44 | | 0.03 | 0.18 |
| Buy and hold | 0.42 | | 0.01 | 0.16 |
| Random trading | 0.31 | | 0.02 | 1.07 |

\* Not a valid comparison of strategies at the moment, see below.

- Students trained without a teacher or on random markets beat all eleven baselines in
  the normal market with every seed. They hold almost only cash in bear markets and are
  fully invested in bull markets. Without a teacher, the return is 9.8 percent with a
  maximum drawdown of 1.8 percent, compared with 3.8 and 6.3 percent for equal weight.
- The learned teacher has the lowest average. Its difference to no teacher is -0.32 in
  the normal market (95 % confidence interval -0.98 to 0.34, p = 0.17) and -0.08 in the
  six stress scenarios (-0.30 to 0.14, p = 0.26). Three seeds are not enough to conclude
  that it is worse.
- Random markets and no teacher perform about equally well.

**Manipulator scenarios.** In the scenarios with two or three manipulators
(`manipulator_dominance`, `mixed_stress`, `adversarial_population`), random trading and
other strategies that trade often score far higher than elsewhere. Manipulators place
large fake orders a few cents from the price and leave them unchanged for several steps
while the price moves on. Whoever trades often can buy below and sell above the current
price. In `manipulator_dominance`, this gain accounts for almost the entire return of
random trading (20.9 of 22.5 percent). In a test in which manipulators renew these orders
at every step, the Sharpe ratio of random trading falls from 1.61 to 0.25. The normal
market contains one manipulator and is hardly affected: the student without a teacher
(seed 42) reaches 1.12 instead of 1.15. The three scenarios are therefore reported
separately.

The reason goes beyond manipulators. Market makers quoted about 0.60 from the price, but
a strategy's orders were limited to 0.01 from it. Orders were therefore only filled when
another agent had mispriced an order. In a test that switches between stocks and cash,
this took seven steps in the median in the normal market, and in several stress scenarios
more than 40 percent of the orders were not filled within 40 steps. In the corrected
market, market makers quote a spread of about 5 basis points and react last, manipulators
renew their orders at every step, and strategies pay the spread.

The low average of the learned teacher comes from two runs whose training broke down.
One run on random markets broke down as well, but recovered. Without a teacher, no run
broke down:

![Sharpe ratio on the reference markets during training](docs/results/three-conditions/training.png)

![Sharpe ratio per scenario](docs/results/three-conditions/scenarios.png)

All strategies except holding cash lose money in the flash crash. With high fees, one
student without a teacher falls far below equal weight.

Data: `docs/results/three-conditions` (the stress rows of `comparison.csv` include the
manipulator scenarios). Figures: `scripts/plot_conditions.py`.

### Earlier results

An earlier student, trained with PPO and without a teacher (1,000 iterations, seed 42),
did not beat equal weight on 20 held-out episodes of 1,000 steps:

| Strategy | Sharpe ratio | Return | Maximum drawdown |
|---|---|---|---|
| Rule that invests only in bull regimes | 1.16 | 9.6 % | 1.7 % |
| Equal weight | 0.44 | 3.8 % | 6.3 % |
| Buy and hold | 0.42 | 3.7 % | 6.4 % |
| Student trained with PPO, no teacher | 0.41 | 4.1 % | 5.4 % |

It held a similar share of cash in bull and bear regimes, although the regime is part
of its observation. This led to the following changes:

- **Direct training instead of PPO.** PPO has to find the effect of small random weight
  changes in the noise of market returns.
- **Mixed starting regimes.** Every episode used to start in a bull market, and about
  40 percent of the episodes contained no other regime.
- **Hidden portfolio state.** The student no longer sees its own cash share. It had
  learned to repeat its last allocation instead of reacting to the market.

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

- Market makers now absorb the orders of the other agents, so the agent population has
  little influence on prices. Scenarios that only change the population, such as
  `momentum_herding`, are close to the normal market.
- In extreme agent populations chosen by a teacher, traded prices can still deviate from
  the fundamental price (up to 1.3 percent on average over an episode in 24 random
  markets, median 0.05 percent).
- The regime is part of the observation, so the student does not have to infer it from
  prices. A simple rule with the same information is a strong baseline.
- The teacher receives one noisy reward per episode and is updated rarely, so it may
  need more training than the student.
- Training on markets chosen by a teacher or at random is not reliably stable. The
  comparison therefore reflects both the choice of markets and the stability of training.
- Three training seeds per condition only reveal large differences.
- The GPU market has not been updated with these corrections and is disabled.

## Repository layout

| Path | Contents |
|---|---|
| `atsm/envs` | Order books, price process, CPU and GPU market environments |
| `atsm/agents` | Agent population, student and teacher |
| `atsm/training` | Direct training, PPO, imitation learning, teacher-student loop, checkpoints |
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
