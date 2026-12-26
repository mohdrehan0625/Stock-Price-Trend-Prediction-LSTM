import numpy as np
import pytest
from src.preprocessing import add_technical_indicators, validate_ohlcv


def test_valid_ohlcv_schema_and_indicators(synthetic_aapl_df):
    enriched = add_technical_indicators(synthetic_aapl_df)
    assert {"SMA_50", "SMA_200", "RSI_14"}.issubset(enriched.columns)
    assert enriched["RSI_14"].between(0.0, 100.0).all()
    assert not enriched.isna().any().any()


def test_missing_column_raises_error(synthetic_aapl_df):
    broken = synthetic_aapl_df.drop(columns=["Close"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_ohlcv(broken)


def test_nan_inf_and_nonpositive_prices_fail(synthetic_aapl_df):
    nan_df = synthetic_aapl_df.copy()
    nan_df.loc[5, "Close"] = np.nan
    with pytest.raises(ValueError, match="NaN or null"):
        validate_ohlcv(nan_df)

    inf_df = synthetic_aapl_df.copy()
    inf_df["Volume"] = inf_df["Volume"].astype(float)
    inf_df.loc[5, "Volume"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        validate_ohlcv(inf_df)

    zero_price = synthetic_aapl_df.copy()
    zero_price.loc[5, "Close"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_ohlcv(zero_price)