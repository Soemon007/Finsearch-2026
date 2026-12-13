import numpy as np
import pandas as pd

# Metric definitions
def total_return(portfolio: pd.DataFrame) -> float:
    """ Returns total percentage return """

    initial = portfolio["PortfolioValue"].iloc[0]
    final = portfolio["PortfolioValue"].iloc[-1]

    return (final - initial) / initial

def daily_returns(portfolio: pd.DataFrame) -> pd.Series:
    """ Returns daily percentage returns """

    return portfolio["PortfolioValue"].pct_change().dropna()

def daily_volatility(portfolio: pd.DataFrame) -> float:
    """ Standard deviation of daily returns """

    returns = daily_returns(portfolio)

    return returns.std()

def annualized_volatility(portfolio: pd.DataFrame, periods_per_year: int = 252) -> float:
    """ Annualized volatility """

    returns = daily_returns(portfolio)

    return returns.std() * np.sqrt(periods_per_year)

def sharpe_ratio(portfolio: pd.DataFrame,
                 risk_free_rate: float = 0,
                 periods_per_year: int = 252) -> float:
    """ Annualized Sharpe Ratio """

    returns = daily_returns(portfolio)
    excess_returns = returns - (risk_free_rate / periods_per_year)

    if excess_returns.std() == 0: return 0.0

    return ((np.sqrt(periods_per_year)* excess_returns.mean())/excess_returns.std())

def max_drawdown(portfolio: pd.DataFrame) -> float:
    """ Maximum Drawdown """

    values = portfolio["PortfolioValue"]
    running_max = values.cummax()
    drawdown = (values - running_max) / running_max

    return drawdown.min()

def final_portfolio_value(portfolio: pd.DataFrame) -> float:
    """ Final portfolio value """

    return portfolio["PortfolioValue"].iloc[-1]

def cagr(portfolio: pd.DataFrame, periods_per_year: int = 252) -> float:
    """Compound annual growth rate."""

    values = portfolio["PortfolioValue"]
    years = (len(values) - 1) / periods_per_year
    if years <= 0:
        return 0.0
    
    return (values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1

def sortino_ratio(portfolio: pd.DataFrame,
                  risk_free_rate: float = 0,
                  periods_per_year: int = 252) -> float:
    """ Annualized Sortino ratio (penalises downside volatility only) """

    returns = daily_returns(portfolio)
    excess_returns = returns - (risk_free_rate / periods_per_year)
    downside_dev = np.sqrt((excess_returns.clip(upper=0) ** 2).mean())
    if downside_dev == 0:
        return 0.0

    return np.sqrt(periods_per_year) * excess_returns.mean() / downside_dev

def evaluate_strategy(portfolio: pd.DataFrame,
                      strategy_name: str = "Strategy") -> None:
    """ Prints all important metrics """

    print("=" * 40)
    print(strategy_name)
    print("=" * 40)

    print(f"Final Portfolio Value : ₹{final_portfolio_value(portfolio):.2f}")
    print(f"Total Return          : {total_return(portfolio)*100:.2f}%")
    print(f"Daily Volatility            : {daily_volatility(portfolio):.4f}")
    print(f"Annualized Volatility : {annualized_volatility(portfolio):.4f}")
    print(f"Sharpe Ratio          : {sharpe_ratio(portfolio):.4f}")
    print(f"Maximum Drawdown      : {max_drawdown(portfolio)*100:.2f}%")
    print(f"CAGR                  : {cagr(portfolio)*100:.2f}%")
    print(f"Sortino Ratio         : {sortino_ratio(portfolio):.4f}")


def compare_strategies(arima_portfolio: pd.DataFrame, dqn_portfolio: pd.DataFrame) -> pd.DataFrame:
    """ Returns a comparison DataFrame """

    comparison = pd.DataFrame({
        "Metric": [
            "Final Portfolio Value",
            "Total Return (%)",
            "Daily Volatility",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Maximum Drawdown (%)",
            "CAGR (%)",
            "Sortino Ratio"
        ],
        "ARIMA": [

            final_portfolio_value(arima_portfolio),
            total_return(arima_portfolio) * 100,
            daily_volatility(arima_portfolio),
            annualized_volatility(arima_portfolio),
            sharpe_ratio(arima_portfolio),
            max_drawdown(arima_portfolio) * 100,
            cagr(arima_portfolio)*100,
            sortino_ratio(arima_portfolio)
        ],

        "DQN": [

            final_portfolio_value(dqn_portfolio),
            total_return(dqn_portfolio) * 100,
            daily_volatility(dqn_portfolio),
            annualized_volatility(dqn_portfolio),
            sharpe_ratio(dqn_portfolio),
            max_drawdown(dqn_portfolio) * 100,
            cagr(dqn_portfolio)*100,
            sortino_ratio(dqn_portfolio)
        ]
        })

    return comparison
