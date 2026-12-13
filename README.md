# FinSearch | End-Term Project 2026

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-4B8BBE?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

We compare two long-only trading strategies on daily NIFTY 50 data from 2010 to 2019. One is a classical ARIMA forecaster. The other is a Double Dueling Deep Q-Network (D3QN) trained with reinforcement learning. Both trade through the same backtesting engine with identical costs and risk rules, and a buy-and-hold portfolio is the benchmark.

This is version 2 of the project. Version 1 is the one submitted for the FinSearch 2026 certificate, and it remains in the repository's commit history. The [changelog](#changes-from-v1) explains what changed and why the v1 numbers no longer hold.

## Results

Test period is 12 Jul 2017 to 31 May 2019 (467 trading days). Starting capital is ₹100,000.

| Metric | ARIMA | D3QN (5-seed ensemble) | Buy & Hold |
| :-- | --: | --: | --: |
| Final value | ₹102,284 | ₹122,300 | ₹122,319 |
| Total return | 2.28% | 22.34% | 22.36% |
| CAGR | 1.23% | 11.52% | 11.53% |
| Annualized volatility | 8.78% | 9.96% | 13.21% |
| Sharpe ratio | 0.18 | 1.14 | 0.89 |
| Sortino ratio | 0.26 | 1.77 | 1.29 |
| Maximum drawdown | −9.56% | −8.14% | −14.24% |
| Trades | 30 | 80 | 1 |

What the numbers say:

- D3QN matched buy-and-hold on return and took about 25% less volatility to get there. Its worst drawdown was 8.1% against 14.2% for the index. It sat in cash on 50% of days.
- ARIMA made almost nothing. An AR(1) model has very little predictive power on daily index returns, which is what you would expect from a liquid market.
- D3QN did not beat the market on return. Its edge is lower risk, and that edge is fragile (see below).

![Equity and drawdown](assets/equity_drawdown.png)

### How fragile the D3QN result is

Individual seeds vary a lot. The same configuration trained with five random seeds gave these test results:

| Seed | Validation Sharpe | Test return | Test Sharpe |
| :-- | --: | --: | --: |
| 42 | 1.09 | 8.77% | 0.49 |
| 7 | 2.04 | 34.47% | 1.95 |
| 123 | 1.90 | 25.34% | 1.27 |
| 2024 | 1.85 | 8.91% | 0.51 |
| 2026 | 1.44 | 28.40% | 1.48 |
| Mean ± std | | 21.18% ± 10.50% | 1.14 ± 0.57 |

Averaging the Q-values of all five networks (the ensemble) is what makes the headline number usable. Any single seed could have landed anywhere between 9% and 34%.

Results also change between machines. PyTorch gives slightly different floating-point results on different CPUs, and those differences grow over thousands of training steps. A run on a cloud Linux machine with identical code gave an ensemble return of 19.35% (Sharpe 1.03) and a seed mean of 11.65%. The table above comes from a MacBook Air run. Treat the D3QN figures as roughly ±5 percentage points.

![D3QN test equity per seed](assets/dqn_test_equity.png)

### Transaction costs

The backtest charges 0.01% per trade plus 0.02% slippage. Indian retail costs are higher once you add brokerage, STT and exchange fees. Re-running the same signals at higher costs:

| Cost per trade | ARIMA | D3QN | Buy & Hold |
| --: | --: | --: | --: |
| 0.01% | 2.28% | 22.34% | 22.36% |
| 0.05% | 1.06% | 18.53% | 22.36% |
| 0.10% | −0.44% | 13.94% | 22.36% |

D3QN trades 80 times in two years, so costs hurt it. At 0.1% per trade it falls 8 points behind buy-and-hold on return.

### Overfitting

The agent memorises its training data. On the 2010 to 2016 training period the greedy policy reaches a Sharpe ratio of about 5, while buy-and-hold over the same years has 0.52. On the held-out validation year it drops to between 1 and 2, and it jumps around from one checkpoint to the next.

![Train vs validation Sharpe](assets/dqn_train_vs_val.png)

We tried to reduce this without changing the model (see [Tuning](#tuning)). Regularisation did shrink the train/validation gap, but validation performance got worse, not better. Our reading is that the technical indicators carry little signal about next-day NIFTY moves, so there is not much for the network to learn beyond the training path itself.

## Conclusion

D3QN beat ARIMA clearly on this test period. It did not beat buy-and-hold on return. It roughly matched it with lower volatility and half the drawdown, but only as a 5-seed ensemble, only at low trading costs, and with results that shift a few points between runs. This is one asset over one two-year window, so none of this is evidence of a strategy that would work live.

## Changes from v1

Version 1 reported 17.63% for ARIMA and 17.93% for D3QN. Those numbers came from a bug and should not be used.

1. **Data ran backwards in time.** The CSV is ordered newest first and v1 never sorted it. Training used 2011 to 2019 and testing replayed 2010 to 2011 in reverse. `preprocessing.py` now parses dates as DD-MM-YYYY and sorts them.
2. **ARIMA traded on stale forecasts.** The signal for day t used the forecast of the return that ended on day t, so every trade acted on a move that had already happened. It now uses the forecast for day t+1.
3. **ARIMA had look-ahead in its thresholds.** Signal z-scores used the mean and standard deviation of the whole test period. They now use training-period statistics.
4. **D3QN trained and tested under different rules.** The training environment had no stop-loss or take-profit, but the backtester did. Both now share the same rules, and a check confirms the environment and backtester give identical portfolio values for the same actions.
5. **Same-day re-entry.** After a stop-loss, the backtester could buy back on the same bar. That no longer happens.
6. **Silent truncation.** D3QN produced 466 signals for 467 prices and `zip` dropped the last price without warning. The backtester now raises an error on a length mismatch.
7. **Buy-and-hold benchmark** added to every table and plot.
8. **D3QN training protocol** changed (random 500-day episodes, 40 training passes instead of 150, smoothed checkpoint selection, 5-seed ensemble). The network, features, reward and actions are the same as v1. See [Tuning](#tuning).

## Tuning

All tuning used a validation year (Jun 2016 to Jul 2017) carved out of the training data. The test period was used once, for the final run. Each experiment trained 2 seeds for 60 passes over the training data. The score is the validation Sharpe ratio averaged over the second half of training, which is less noisy than picking the single best checkpoint.

| Experiment | Validation Sharpe | Train Sharpe | Kept? |
| :-- | --: | --: | :-- |
| Baseline (v1 protocol) | 1.02 | 6.25 | |
| Random 250-day episodes | 0.85 | 5.69 | No |
| Random 500-day episodes | 1.20 | 5.33 | Yes |
| 250-day + weight decay, 32 hidden units, input noise | 0.56 | 4.12 | No |
| Same, without input noise | 0.63 | 4.42 | No |
| 250-day + regularisation + gamma 0.9 | 0.75 | 4.37 | No |
| 250-day + regularisation + gamma 0.95 | 1.19 | 4.46 | No |
| 250-day + regularisation + cosine learning-rate decay | 0.87 | 4.11 | No |

Buy-and-hold has a validation Sharpe of 1.27. Validation scores swing by about ±0.7 between checkpoints, so most of these differences are noise. We kept only the change with a clear and consistent effect. The regularisation, gamma and learning-rate runs were built on 250-day episodes, which was the plan before the 500-day result came in. None of them improved on their own base, so we did not repeat them on 500-day episodes. Validation Sharpe peaked between 20 and 40 passes in the baseline and 500-day runs, so we cut training from 150 passes to 40.

To rerun or add experiments, edit `EXPERIMENTS` in `experiments.py`. Results append to `results/experiments.csv` and never touch the test set.

## Getting started

```bash
git clone https://github.com/Soemon007/Finsearch-2026.git
cd Finsearch-2026
pip install -r requirements.txt

python main.py --quick     # smoke test, about 1 minute
python main.py             # full run, a few minutes on a recent laptop CPU
python experiments.py --list
```

`main.py` writes everything to `results/`, including the comparison table, cost sensitivity, all plots, trade logs and the trained D3QN weights. Plots are saved to files, so the run needs no interaction.

## Repository structure

```text
.
├── main.py                    # full pipeline: data → ARIMA → D3QN → comparison
├── experiments.py             # D3QN tuning runs, validation only
├── data/
│   └── Historical_Data.csv    # NIFTY 50 daily OHLCV, 2010 to 2019
├── modules/
│   ├── preprocessing.py       # parse, clean, sort by date
│   ├── feature_engineering.py # open-price log-returns, 80/20 split
│   ├── aic.py                 # ARIMA(p,0,q) order search by AIC
│   ├── arima.py               # forecasts, z-score signals
│   ├── dqn.py                 # features, environment, D3QN agent, training
│   ├── backtest.py            # execution engine, buy-and-hold, cost sensitivity
│   ├── metric.py              # return, Sharpe, Sortino, drawdown, CAGR
│   └── plotting.py            # equity and drawdown chart
├── assets/                    # figures used in this README
├── results/                   # generated output (gitignored)
├── requirements.txt
└── LICENSE
```

## Data

Daily NIFTY 50 index data from 4 Jan 2010 to 31 May 2019, 2,335 trading days, with Open, High, Low, Close and Volume. Every part of the pipeline uses the opening price, so features, signals, execution and valuation all run on one series.

| Split | Period | Days | Used for |
| :-- | :-- | --: | :-- |
| Training | Mar 2010 to Jun 2016 | 1,545 | ARIMA fit, D3QN training |
| Validation | Jun 2016 to Jul 2017 | 273 | D3QN checkpoint selection and tuning |
| Test | Jul 2017 to May 2019 | 467 | Final evaluation, used once |

ARIMA fits on training plus validation (Jan 2010 to Jul 2017), since it has nothing to tune. D3QN's training rows start in March because the first 49 days only feed the 50-day moving average.

## Methodology

### ARIMA

1. Compute daily log-returns of the open price.
2. Grid-search ARIMA(p, 0, q) for p and q from 0 to 3 and keep the lowest AIC. This selects AR(1).
3. Each day, forecast the next day's return. The model is fit once on training data and is not refit during the test.
4. Smooth forecasts with a 3-day moving average and convert them to z-scores using training-period statistics.
5. Buy when z > 1. Exit to cash when z < −1.

### D3QN

| Part | Setting |
| :-- | :-- |
| State | 9 technical features plus a position flag. The features are price/SMA5, SMA5/SMA20, SMA20/SMA50, 5- and 10-day momentum, 10-day volatility, RSI(14), MACD histogram relative to price, and Bollinger %B. All are z-normalised with training statistics. |
| Actions | Sell (exit to cash), Hold, Buy |
| Reward | Next-day portfolio return divided by recent downside volatility, minus a small penalty for flipping between buy and sell, clipped to ±5 |
| Network | One shared 64-unit layer, then separate value and advantage streams (dueling architecture) |
| Learning | Double Q-learning, 20,000-transition replay buffer, Huber loss, Adam at 5e-4, soft target updates with τ = 0.005, γ = 0.99 |
| Exploration | ε-greedy from 1.0 decaying by 3% per pass over the data, floor 0.02 |
| Episodes | Random 500-day windows from the training period |
| Budget | 40 passes over the training data (61,760 gradient steps) per seed |
| Checkpoint | Validated after every pass. The chosen checkpoint sits at the centre of the best 5-point rolling average of validation Sharpe. |
| Final policy | Q-values averaged over 5 seeds (42, 7, 123, 2024, 2026) |
| Acting rule | Buy or sell only when that action's Q-value beats the others by 0.10. Otherwise hold. |

### Backtest

Both strategies and the benchmark run through `modules/backtest.py`.

| Rule | Value |
| :-- | :-- |
| Starting capital | ₹100,000 |
| Position | Long-only, all-in or all cash, fractional units allowed |
| Transaction cost | 0.01% of trade value |
| Slippage | 0.02% against the trader |
| Stop-loss | Exit at −3% from entry |
| Take-profit | Exit at +15% from entry |
| Re-entry | Not allowed on the same day as a forced exit |

Buy-and-hold pays the same costs but has no stop-loss or take-profit. Sharpe and Sortino ratios use a zero risk-free rate and 252 trading days a year.

## Limitations

- One asset and one test window. A different two-year period could reverse the ranking.
- NIFTY 50 is a price index. Buy-and-hold here excludes dividends, worth roughly 1 to 1.5% a year, so the real benchmark is a little harder to beat.
- Trades fill at the day's opening price, which assumes you can trade at a price you only see once it prints.
- D3QN results depend on the random seed and on the hardware.
- Validation is a single year. Choosing checkpoints and settings on it adds some optimism, and seed 7 in our cloud run showed it (best validation score, worst test result).

## Contributors

| Name | GitHub |
| :-- | :-- |
| Rehan | @Soemon007 |
| Arnav | @VadapavR9 |
| Nishant | @nish2007-ui |

## License

MIT. See [LICENSE](LICENSE). Built for the FinSearch 2026 End-Term Project at IIT Bombay.
