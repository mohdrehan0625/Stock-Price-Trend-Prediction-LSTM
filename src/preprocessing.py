import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]
WINDOW_SIZE = 60


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate OHLCV schema, numeric types, missing/infinite values, and minimum length."""
    if df.empty:
        raise ValueError("Input OHLCV DataFrame is empty.")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    clean = df[REQUIRED_COLS].copy()

    for col in REQUIRED_COLS:
        if not pd.api.types.is_numeric_dtype(clean[col]):
            raise TypeError(f"Column '{col}' must be numeric, got {clean[col].dtype}")

    if clean.isna().any().any():
        raise ValueError("Dataset contains NaN or null values.")

    if not np.isfinite(clean.to_numpy()).all():
        raise ValueError("Dataset contains infinite (-inf or inf) values.")

    if (clean["Close"] <= 0).any():
        raise ValueError("Close prices must be strictly positive.")

    return clean


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 50-day SMA, 200-day SMA, and 14-day Wilder RSI."""
    out = validate_ohlcv(df)
    out["SMA_50"] = out["Close"].rolling(window=50, min_periods=1).mean()
    out["SMA_200"] = out["Close"].rolling(window=200, min_periods=1).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0.0).rolling(window=14, min_periods=1).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=14, min_periods=1).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    return out


def create_sequences(scaled_values: np.ndarray, window_size: int = WINDOW_SIZE):
    """Transform 2D scaled array (N, 1) into 3D LSTM tensors (samples, window_size, 1)."""
    if len(scaled_values) <= window_size:
        raise ValueError(f"Need more than {window_size} rows to build sequences, got {len(scaled_values)}.")

    X, y = [], []
    for i in range(window_size, len(scaled_values)):
        X.append(scaled_values[i - window_size : i, 0])
        y.append(scaled_values[i, 0])

    X_arr = np.array(X, dtype=np.float32).reshape(-1, window_size, 1)
    y_arr = np.array(y, dtype=np.float32)
    return X_arr, y_arr


def prepare_train_test_sequences(
    df: pd.DataFrame, train_ratio: float = 0.8, window_size: int = WINDOW_SIZE
):
    """Chronological 80/20 split with train-only MinMaxScaler fit to prevent look-ahead leakage."""
    clean = validate_ohlcv(df)
    close_prices = clean[["Close"]].to_numpy(dtype=np.float32)

    split_idx = int(len(close_prices) * train_ratio)
    if split_idx <= window_size or (len(close_prices) - split_idx) <= 0:
        raise ValueError("Dataset too short for chronological split with given window_size.")

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(close_prices[:split_idx])

    # Include last `window_size` training rows as context for the first test sequence without refitting scaler
    test_context = close_prices[split_idx - window_size :]
    test_scaled = scaler.transform(test_context)

    X_train, y_train = create_sequences(train_scaled, window_size=window_size)
    X_test, y_test = create_sequences(test_scaled, window_size=window_size)
    return X_train, y_train, X_test, y_test, scaler, split_idx