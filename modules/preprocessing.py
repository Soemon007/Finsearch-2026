from pathlib import Path

import pandas as pd

def preprocessing(file_path: str | Path) -> pd.DataFrame:
    """ Load NIFTY data and return the cleaned up version after sorting it by date """

    data = pd.read_csv(file_path)
    data.rename(columns = {'Price':'Close', 'Vol.':'Volume'}, inplace = True)

    column_list = ['Close', 'Open', 'High', 'Low']

    data['Date'] = pd.to_datetime(data['Date'], errors = 'coerce', format = "%d-%m-%Y")

    for cols in column_list:
        data[cols] = data[cols].str.replace(",", "")
        data[cols] = pd.to_numeric(data[cols], errors= 'coerce')

    # Formatting Volume column correctly
    data['Volume'] = data['Volume'].str.replace(r"M$","", regex = True)
    data['Volume'] = pd.to_numeric(data['Volume'])*1e6

    # Re-ordering columns
    reordered_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    data = data[reordered_columns]

    data = data.sort_values(by="Date").reset_index(drop=True)

    # Assertions for double checking data
    assert not data.isna().any().any(), "Parsing produced NaNs"
    assert data["Date"].is_monotonic_increasing
    
    return data
