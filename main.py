from preprocessing import preprocessing
from feature_engineering import feature_engineering
from AIC import AIC
from ARIMA import arima_modelling, forecast_and_trade, arima_summary
from DQN import dqn_modelling, dqn_summary
from backtest import buy_and_hold
from metric import evaluate_strategy, compare_strategies

from pathlib import Path
ROOT = Path(__file__).resolve().parent
df = preprocessing(ROOT / "data" / "Historical_Data.csv")

def main() -> None:
    df = preprocessing("Historical_Data.csv")
    train_series, test_series, train_prices, test_prices = feature_engineering(df)

    # Benchmark
    bh_portfolio, _ = buy_and_hold(test_prices)
    evaluate_strategy(bh_portfolio, "Buy & Hold")

    # ARIMA
    best_order, best_aic = AIC(train_series)
    results = arima_modelling(best_order, train_series)
    arima_portfolio, arima_trades, forecast, signals = forecast_and_trade(
        results, test_series, test_prices)
    arima_summary(arima_portfolio, arima_trades, signals)

    # D3QN
    dqn_portfolio, dqn_trades, best, seed_results = dqn_modelling(train_prices, test_prices)
    dqn_summary(seed_results, best)
    evaluate_strategy(dqn_portfolio, "D3QN (selected seed)")

    # Comparison
    print(compare_strategies(arima_portfolio, dqn_portfolio).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
