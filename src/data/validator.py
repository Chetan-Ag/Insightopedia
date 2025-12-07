import pandas as pd
import numpy as np

def validate_price_data(df: pd.DataFrame):
    """Validate OHLCV data for ML and indicator safety."""
    
    # 1. Check empty dataframe
    if df is None or df.empty:
        return False, "Dataframe is empty. Invalid ticker or failed download."
    
    # 2. Required columns
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in required_cols:
        if col not in df.columns:
            return False, f"Missing column: {col}"
    
    # 3. NaN / Infinite values
    if df.isna().sum().sum() > 0:
        return False, "Data contains NaN values."
    
    if np.isinf(df.values).any():
        return False, "Data contains infinite values."

    # 4. Index must be datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        return False, "Index is not a DatetimeIndex."
    
    # 5. Ensure sorted
    if not df.index.is_monotonic_increasing:
        return False, "Datetime index is not sorted."
    
    # 6. Duplicate timestamps
    if df.index.duplicated().any():
        return False, "Duplicate timestamps detected."
    
    # 7. Check numeric validity
    if (df[["Open","High","Low","Close"]] <= 0).any().any():
        return False, "Price values must be positive."

    # 8. Logical OHLC consistency
    if (df["High"] < df["Low"]).any():
        return False, "Invalid data: High < Low detected."

    if (df["Open"] < df["Low"]).any():
        return False, "Invalid data: Open < Low detected."

    if (df["Open"] > df["High"]).any():
        return False, "Invalid data: Open > High detected."

    if (df["Close"] < df["Low"]).any():
        return False, "Invalid data: Close < Low detected."

    if (df["Close"] > df["High"]).any():
        return False, "Invalid data: Close > High detected."
    
    # 9. Check minimum length
    if len(df) < 200:
        return False, "Not enough historical data (minimum 200 rows required)."

    return True, "Data OK"
