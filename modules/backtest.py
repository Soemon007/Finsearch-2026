import pandas as pd

def backtester(
    signals,
    prices: pd.Series,
    initial_cash: float = 100_000,
    position_size: float = 1.0,
    transaction_cost: float = 0.0001,
    slippage: float = 0.0002,
    stop_loss: float = 0.03,
    take_profit: float = 0.15,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ 
    Long-only backtester with costs, slippage, stop-loss and take-profit 
    signals: 1 = Buy, 0 = Hold, -1 = Sell (exit to cash), one per price.
    Returns (portfolio, trades) DataFrames.
    """

    signals = list(signals)
    if len(signals) != len(prices):
        raise ValueError(f"{len(signals)} signals for {len(prices)} prices")

    # initialization
    cash = float(initial_cash)
    shares = 0.0
    entry_price = None
    portfolio_history = []
    trade_history = []

    # actions
    def record_trade(day, kind, price, qty):
        trade_history.append({"Day": day, "Type": kind, "Price": price, "Shares": qty})

    def sell_all(day, price, kind):
        nonlocal cash, shares, entry_price
        execution_price = price * (1 - slippage)
        revenue = shares * execution_price
        cash += revenue * (1 - transaction_cost)
        record_trade(day, kind, execution_price, shares)
        shares = 0.0
        entry_price = None

    for i, (signal, price) in enumerate(zip(signals, prices)):
        exited_today = False

        # Risk exits first
        if shares > 0:
            return_pct = (price - entry_price) / entry_price
            if return_pct <= -stop_loss:
                sell_all(i, price, "STOP LOSS")
                exited_today = True
            elif return_pct >= take_profit:
                sell_all(i, price, "TAKE PROFIT")
                exited_today = True

        # Strategy signals
        if signal == 1 and shares == 0 and not exited_today:
            execution_price = price * (1 + slippage)
            capital_used = cash * position_size
            shares = capital_used / (execution_price * (1 + transaction_cost))
            cash -= shares * execution_price * (1 + transaction_cost)
            entry_price = execution_price
            record_trade(i, "BUY", execution_price, shares)

        elif signal == -1 and shares > 0:
            sell_all(i, price, "SELL")

        portfolio_history.append({
            "Day": i,
            "Price": price,
            "Signal": signal,
            "Cash": cash,
            "Shares": shares,
            "PortfolioValue": cash + shares * price,
        })
    portfolio = pd.DataFrame(portfolio_history)
    trades = pd.DataFrame(trade_history, columns=["Day", "Type", "Price", "Shares"])

    return portfolio, trades


def buy_and_hold(prices: pd.Series, **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ Benchmark: buy on day 0, hold to the end. Same costs, no stop-loss/take-profit """

    signals = [1] + [0] * (len(prices) - 1)
    kwargs.setdefault("stop_loss", float("inf"))
    kwargs.setdefault("take_profit", float("inf"))

    return backtester(signals, prices, **kwargs)


def cost_sensitivity(portfolios: dict[str, pd.DataFrame], prices: pd.Series,
                     costs: list[float]) -> pd.DataFrame:
    """ Re-run each strategy's own signals (the "Signal" column) at different transaction costs.

    Buy & Hold is re-run with buy_and_hold() so it keeps no stop-loss/take-profit.
    Returns total return (%) per strategy and cost level.
    """

    rows = []
    for cost in costs:
        row = {"Transaction cost (%)": cost * 100}
        for name, portfolio in portfolios.items():
            if name == "Buy & Hold":
                rerun, _ = buy_and_hold(prices, transaction_cost=cost)
            else:
                rerun, _ = backtester(portfolio["Signal"], prices, transaction_cost=cost)
            values = rerun["PortfolioValue"]
            row[name] = (values.iloc[-1] / values.iloc[0] - 1) * 100
        rows.append(row)

    return pd.DataFrame(rows)
