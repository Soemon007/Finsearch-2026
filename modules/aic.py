import warnings

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def select_arima_order(train_series: pd.Series, max_p: int = 3, max_q: int = 3,
                       verbose: bool = True) -> tuple[tuple[int, int, int], float]:
    """ Grid-search ARIMA(p, 0, q) on training data and return the order with the lowest AIC """

    best_aic = float("inf")
    best_order = None

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    result = ARIMA(train_series, order=(p, 0, q)).fit()
            except Exception as e:
                print(f"ARIMA({p},0,{q}) failed: {e}")
                continue

            if verbose:
                print(f"ARIMA({p},0,{q}) -> AIC = {result.aic:.2f}")
            if result.aic < best_aic:
                best_aic, best_order = result.aic, (p, 0, q)

    if best_order is None:
        raise RuntimeError("No ARIMA order could be fitted")

    print(f"Best order: {best_order} | AIC: {best_aic:.2f}")
    return best_order, best_aic
