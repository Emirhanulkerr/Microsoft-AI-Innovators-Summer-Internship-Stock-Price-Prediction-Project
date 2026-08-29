"""Data loading, normalization, and sliding-window sequence construction."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler


def load_close_prices(csv_path: str) -> pd.DataFrame:
    """Load a CSV with Date, Close columns, sorted by date."""
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df[["Date", "Close"]]


def make_sequences(values: np.ndarray, lookback: int):
    """
    Turn a 1D array of prices into (X, y) sequences using a sliding window:
    X[i] = values[i : i+lookback]   -> the past `lookback` days
    y[i] = values[i+lookback]       -> the next day's price
    """
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i : i + lookback])
        y.append(values[i + lookback])
    return np.array(X), np.array(y)


def prepare_data(csv_path: str, lookback: int = 20, train_frac: float = 0.8):
    """
    Full pipeline: load -> scale to [-1, 1] -> build sliding windows ->
    chronological train/test split -> torch tensors.

    Returns a dict with tensors, the fitted scaler (needed to invert
    predictions back to real price units), and the raw dataframe.
    """
    df = load_close_prices(csv_path)
    close = df["Close"].values.reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaled = scaler.fit_transform(close)

    X, y = make_sequences(scaled.flatten(), lookback)

    split = int(len(X) * train_frac)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # PyTorch RNNs expect input shaped (batch, seq_len, input_size)
    X_train_t = torch.from_numpy(X_train).float().unsqueeze(-1)
    X_test_t = torch.from_numpy(X_test).float().unsqueeze(-1)
    y_train_t = torch.from_numpy(y_train).float().unsqueeze(-1)
    y_test_t = torch.from_numpy(y_test).float().unsqueeze(-1)

    return {
        "df": df,
        "scaler": scaler,
        "lookback": lookback,
        "X_train": X_train_t,
        "y_train": y_train_t,
        "X_test": X_test_t,
        "y_test": y_test_t,
        "split_index": split + lookback,  # index into df where test period starts
    }
