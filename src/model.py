from pathlib import Path
import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input, Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM
from src.preprocessing import WINDOW_SIZE


def build_stacked_lstm(window_size: int = WINDOW_SIZE, seed: int = 42) -> Sequential:
    """Build 2-layer Stacked LSTM (50 -> 50 units + 0.2 Dropout) matching project report."""
    tf.keras.utils.set_random_seed(seed)
    model = Sequential(
        [
            Input(shape=(window_size, 1)),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 10,
    batch_size: int = 32,
    seed: int = 42,
):
    model = build_stacked_lstm(window_size=X_train.shape[1], seed=seed)
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=0,
    )
    return model, history


def save_artifacts(model, scaler, out_dir: str | Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "lstm_model.keras"
    scaler_path = out_dir / "scaler.joblib"
    model.save(model_path)
    joblib.dump(scaler, scaler_path)
    return model_path, scaler_path


def load_artifacts(out_dir: str | Path):
    out_dir = Path(out_dir)
    model = tf.keras.models.load_model(out_dir / "lstm_model.keras")
    scaler = joblib.load(out_dir / "scaler.joblib")
    return model, scaler


def predict_prices(model, scaler, X_seq: np.ndarray) -> np.ndarray:
    """Predict scaled prices and inverse-transform back to USD."""
    if X_seq.ndim != 3 or X_seq.shape[2] != 1:
        raise ValueError(f"Expected 3D tensor (samples, window, 1), got {X_seq.shape}")
    scaled_preds = model(X_seq, training=False).numpy()
    return scaler.inverse_transform(scaled_preds).reshape(-1)