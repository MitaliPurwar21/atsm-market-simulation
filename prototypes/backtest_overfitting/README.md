# Prototype: how much does the best of N backtests overstate skill?

A first step toward the research idea
[Benchmarking Backtest Overfitting Tests](https://github.com/gpsaggese/gpsaggese.github.io/blob/master/research/ideas/Benchmarking_Backtest_Overfitting_Tests.md).
The simulator provides the prices, so the true Sharpe ratio of every strategy is known.

```bash
python prototypes/backtest_overfitting/prototype.py
```

![Best of N backtests](figure.png)

**N strategies without skill.** Each strategy goes long or short in five assets at
random and holds every position for 20 steps. Its true Sharpe ratio is zero. The best of
N is selected in a backtest of 1,000 steps and then runs on new prices.

| N | 1 | 10 | 100 | 1,000 | 10,000 |
|---|---|---|---|---|---|
| Sharpe ratio of the best backtest | 0.03 | 0.84 | 1.28 | 1.64 | 1.92 |
| Same strategy on new prices | 0.04 | -0.02 | -0.05 | 0.01 | 0.00 |
| Accepted without correcting for N | 7 % | 50 % | 100 % | 100 % | 100 % |
| Accepted by the deflated Sharpe ratio | 7 % | 0 % | 0.2 % | 0 % | 0 % |

The gap grows like sqrt(log N) (R^2 = 0.99) rather than like log N (R^2 = 0.95).

**One skilled strategy among N.** The skilled strategy knows the market regime in some of
the blocks. The deflated Sharpe ratio avoids false discoveries, but also misses most of
the skill: with a true Sharpe ratio of 0.95, the skilled strategy is selected and
confirmed in 74 percent of the runs for N = 1, 21 percent for N = 100 and 8 percent for
N = 10,000.

Averages of 500 runs, annualized with 252 steps per year. Trading costs are not included,
the strategies are independent of each other, and only one correction is tested.
