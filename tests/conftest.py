import numpy as np
import pandas as pd
import pytest
from src.model import train_lstm
from src.preprocessing import prepare_train_test_sequences


@pytest.fixture(scope="session")
def synthetic_aapl_df() -> pd.DataFrame:
    """Generate 350 trading days of realistic smooth upward trend + cyclical wave."""
    rng = np.random.default_rng(42)
    n = 350
    t = np.arange(n, dtype=np.float64)
    close = 110.0 + 0.08 * t + 4.0 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0.0, 0.35, size=n)
    open_p = close - rng.uniform(-0.5, 0.5, size=n)
    high_p = np.maximum(open_p, close) + rng.uniform(0.1, 1.0, size=n)
    low_p = np.minimum(open_p, close) - rng.uniform(0.1, 1.0, size=n)
    volume = rng.integers(30_000_000, 90_000_000, size=n)

    return pd.DataFrame(
        {"Open": open_p, "High": high_p, "Low": low_p, "Close": close, "Volume": volume}
    )


@pytest.fixture(scope="session")
def trained_lstm_bundle(synthetic_aapl_df):
    X_train, y_train, X_test, y_test, scaler, split_idx = prepare_train_test_sequences(
        synthetic_aapl_df, train_ratio=0.8, window_size=60
    )
    model, history = train_lstm(X_train, y_train, epochs=12, batch_size=32, seed=42)
    return model, history, X_train, y_train, X_test, y_test, scaler, split_idx