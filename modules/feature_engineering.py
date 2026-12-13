import numpy as np
import pandas as pd

def feature_engineering(data: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """ Compute open-price log-returns and split chronologically into train/test """

    data = data.copy()

    # Transforming Data
    data['Returns'] = data["Open"].pct_change()
    data['LogReturns'] = np.log(1 + data['Returns'])

    series = data['LogReturns'].dropna()
    prices = data['Open'].loc[series.index]

    # Test-Train split
    split = int(0.8 * len(series))

    train_series = series.iloc[:split]
    test_series = series.iloc[split:]

    train_prices = prices.iloc[:split]
    test_prices = prices.iloc[split:]

    assert train_prices.index[-1] < test_prices.index[0]

    return train_series, test_series, train_prices, test_prices
