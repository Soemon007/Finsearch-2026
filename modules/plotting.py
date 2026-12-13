from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_and_drawdown(portfolios: dict[str, pd.DataFrame], dates: pd.Series,
                             path: str | Path) -> None:
    """ Equity curves (top) and drawdowns (bottom) for every strategy on one figure """

    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                       gridspec_kw={"height_ratios": [2, 1]})
    for name, portfolio in portfolios.items():
        values = portfolio["PortfolioValue"].to_numpy()
        running_max = pd.Series(values).cummax().to_numpy()
        ax_eq.plot(dates, values, label=name)
        ax_dd.plot(dates, (values / running_max - 1) * 100, label=name)

    ax_eq.set_title("Test Period: Portfolio Value")
    ax_eq.set_ylabel("Portfolio Value (Rs.)")
    ax_eq.grid(True)
    ax_eq.legend()
    ax_dd.set_title("Drawdown")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Date")
    ax_dd.grid(True)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
