import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true_usd: np.ndarray, y_pred_usd: np.ndarray) -> dict:
    """Compute time-series price forecasting metrics in USD."""
    y_true = np.asarray(y_true_usd, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred_usd, dtype=np.float64).reshape(-1)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-8, None))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    # Directional accuracy: % of days where predicted price change sign matches actual change sign
    if len(y_true) > 1:
        actual_dir = np.sign(np.diff(y_true))
        pred_dir = np.sign(np.diff(y_pred))
        dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)
    else:
        dir_acc = 0.0

    return {
        "rmse_usd": rmse,
        "mae_usd": mae,
        "mape_pct": mape,
        "r2": r2,
        "directional_accuracy_pct": dir_acc,
    }