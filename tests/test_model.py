import numpy as np
from src.evaluate import compute_regression_metrics
from src.model import build_stacked_lstm, load_artifacts, predict_prices, save_artifacts


def test_stacked_lstm_architecture():
    model = build_stacked_lstm(window_size=60, seed=42)
    layer_types = [type(layer).__name__ for layer in model.layers]
    assert layer_types == ["LSTM", "Dropout", "LSTM", "Dropout", "Dense", "Dense"]
    assert model.output_shape == (None, 1)


def test_serialization_round_trip(trained_lstm_bundle, tmp_path):
    model, _, _, _, X_test, _, scaler, _ = trained_lstm_bundle
    save_artifacts(model, scaler, tmp_path)
    reloaded_model, reloaded_scaler = load_artifacts(tmp_path)

    orig_preds = predict_prices(model, scaler, X_test)
    reloaded_preds = predict_prices(reloaded_model, reloaded_scaler, X_test)
    assert np.allclose(orig_preds, reloaded_preds, atol=1e-5)


def test_regression_metrics_and_gates(trained_lstm_bundle):
    model, history, _, _, X_test, y_test, scaler, _ = trained_lstm_bundle
    y_true_usd = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
    y_pred_usd = predict_prices(model, scaler, X_test)

    metrics = compute_regression_metrics(y_true_usd, y_pred_usd)
    final_loss = float(history.history["loss"][-1])

    assert final_loss < 0.05
    assert metrics["rmse_usd"] < 5.0
    assert metrics["mae_usd"] < 4.0
    assert metrics["mape_pct"] < 5.0