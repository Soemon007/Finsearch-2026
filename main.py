import argparse
from pathlib import Path

import torch

from modules.preprocessing import preprocessing
from modules.feature_engineering import feature_engineering
from modules.aic import select_arima_order
from modules.arima import arima_modelling, forecast_and_trade, arima_summary
from modules.dqn import DEFAULT_CONFIG, EPOCH_STEPS, dqn_modelling, dqn_summary, make_config
from modules.backtest import buy_and_hold, cost_sensitivity
from modules.metric import evaluate_strategy, compare_strategies
from modules.plotting import plot_equity_and_drawdown

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Historical_Data.csv"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="ARIMA vs D3QN on NIFTY 50")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 1 seed, 3 epochs of D3QN training")
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    if args.quick:
        config = make_config(seeds=[42], total_steps=3 * EPOCH_STEPS)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = preprocessing(DATA_PATH)
    train_series, test_series, train_prices, test_prices = feature_engineering(df)
    test_dates = df.loc[test_prices.index, "Date"]

    # Benchmark
    bh_portfolio, _ = buy_and_hold(test_prices)
    evaluate_strategy(bh_portfolio, "Buy & Hold")

    # ARIMA
    best_order, best_aic = select_arima_order(train_series)
    results = arima_modelling(best_order, train_series)
    arima_portfolio, arima_trades, forecast, signals = forecast_and_trade(
        results, test_series, test_prices)
    arima_summary(arima_portfolio, arima_trades, signals, results_dir=RESULTS_DIR)

    # D3QN
    dqn_portfolio, dqn_trades, headline, seed_results, ensemble = dqn_modelling(
        train_prices, test_prices, config)
    dqn_summary(seed_results, headline, ensemble, results_dir=RESULTS_DIR)
    torch.save({r["seed"]: r["weights"] for r in seed_results}, RESULTS_DIR / "dqn_weights.pt")
    evaluate_strategy(dqn_portfolio, f"D3QN ({headline['seed']})")

    # Comparison
    portfolios = {"ARIMA": arima_portfolio, "D3QN": dqn_portfolio, "Buy & Hold": bh_portfolio}
    comparison = compare_strategies(portfolios)
    print("\n" + comparison.round(4).to_string(index=False))
    comparison.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    # Cost sensitivity: same signals, higher transaction costs
    sensitivity = cost_sensitivity(portfolios, test_prices, costs=[0.0001, 0.0005, 0.001])
    print("\nTotal return (%) by transaction cost:")
    print(sensitivity.round(2).to_string(index=False))
    sensitivity.to_csv(RESULTS_DIR / "cost_sensitivity.csv", index=False)

    plot_equity_and_drawdown(portfolios, test_dates, RESULTS_DIR / "equity_drawdown.png")
    print(f"\nAll results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
