import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

from backtest import backtester
from metric import evaluate_strategy


def arima_modelling(best_order: tuple[int, int, int], train_series: pd.Series):
    """ Fit ARIMA on training log-returns """
    
    results = ARIMA(train_series, order=best_order).fit()
    print(results.summary())

    return results


def forecast_and_trade(results, test_series: pd.Series, test_prices: pd.Series,
                       z_threshold: float = 1.0, smooth: int = 3):
    """ One-step-ahead forecasts -> z-score signals -> backtest

    Timing: on day t we trade at Open_t, so the signal may only use returns up to r_t.
    The forecast of the NEXT return r_{t+1} is fittedvalues[t+1], so we shift by -1.
    """

    # Continue the fitted state into the test period (no re-fitting, no leakage)
    full = results.append(test_series)
    next_ret_forecast = full.fittedvalues.shift(-1)          
    smoothed = next_ret_forecast.rolling(smooth, min_periods=1).mean()

    # Normalise with TRAINING stats only
    train_part = smoothed.loc[results.fittedvalues.index].iloc[:-1]
    mu, sigma = train_part.mean(), max(train_part.std(), 1e-8)

    test_forecast = smoothed.loc[test_series.index]
    z = (test_forecast - mu) / sigma
    signals = np.select([z > z_threshold, z < -z_threshold], [1, -1], default=0)
    signals[-1] = 0   # no forecast beyond the last day

    portfolio, trades = backtester(signals, test_prices)

    return portfolio, trades, test_forecast, signals


def arima_summary(portfolio: pd.DataFrame, trades: pd.DataFrame, signals) -> None:

    values, counts = np.unique(signals, return_counts=True)
    print("Signal counts:", dict(zip(values.tolist(), counts.tolist())))
    print("Trades:", trades["Type"].value_counts().to_dict())

    plt.figure(figsize=(12, 6))
    plt.plot(portfolio["PortfolioValue"])
    plt.title("ARIMA Portfolio Value")
    plt.xlabel("Trading Day")
    plt.ylabel("Portfolio Value")
    plt.grid(True)
    plt.show()

    evaluate_strategy(portfolio, "ARIMA")
