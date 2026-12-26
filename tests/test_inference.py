import numpy as np
import pytest
from src.model import predict_prices


def test_invalid_tensor_shape_raises_error(trained_lstm_bundle):
    model, _, _, _, _, _, scaler, _ = trained_lstm_bundle
    bad_2d = np.ones((10, 60), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected 3D tensor"):
        predict_prices(model, scaler, bad_2d)


@pytest.mark.parametrize("batch_size", [1, 50, 200])
def test_lstm_inference_latency_benchmark(benchmark, trained_lstm_bundle, batch_size):
    model, _, _, _, X_test, _, scaler, _ = trained_lstm_bundle
    reps = int(np.ceil(batch_size / len(X_test)))
    batch = np.tile(X_test, (reps, 1, 1))[:batch_size]

    preds = benchmark(predict_prices, model, scaler, batch)
    assert preds.shape == (batch_size,)
    assert np.isfinite(preds).all()