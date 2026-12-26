import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler
from src.preprocessing import WINDOW_SIZE, create_sequences, prepare_train_test_sequences


def test_chronological_split_and_tensor_shapes(synthetic_aapl_df):
    X_train, y_train, X_test, y_test, _, split_idx = prepare_train_test_sequences(
        synthetic_aapl_df, train_ratio=0.8, window_size=WINDOW_SIZE
    )
    assert split_idx == int(len(synthetic_aapl_df) * 0.8)
    assert X_train.shape == (split_idx - WINDOW_SIZE, WINDOW_SIZE, 1)
    assert X_test.shape == (len(synthetic_aapl_df) - split_idx, WINDOW_SIZE, 1)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_scaler_fits_on_train_split_only(synthetic_aapl_df):
    _, _, _, _, scaler, split_idx = prepare_train_test_sequences(synthetic_aapl_df)
    train_close = synthetic_aapl_df[["Close"]].iloc[:split_idx].to_numpy()
    full_close = synthetic_aapl_df[["Close"]].to_numpy()

    expected_scaler = MinMaxScaler().fit(train_close)
    full_scaler = MinMaxScaler().fit(full_close)

    assert np.allclose(scaler.data_max_, expected_scaler.data_max_)
    assert np.allclose(scaler.data_min_, expected_scaler.data_min_)
    assert not np.allclose(scaler.data_max_, full_scaler.data_max_)


def test_short_sequence_raises_clean_error():
    too_short = np.ones((40, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="Need more than 60 rows"):
        create_sequences(too_short, window_size=60)