import pandas as pd
import numpy as np
from src.utils.logger import get_logger
from configs.settings import MAX_DATA_LOSS_PERCENT

logger = get_logger("label_builder")


def add_future_returns(df: pd.DataFrame, horizons: list = [1, 3, 5, 10, 21]) -> pd.DataFrame:
    """Calculate future returns for multiple horizons."""
    logger.info(f"Adding future returns for horizons: {horizons}")
    for n in horizons:
        future_returns = (df["Close"].shift(-n) / df["Close"] - 1).clip(-0.5, 0.5)
        df[f"Future_{n}D_Return"] = future_returns
    return df


def add_signal_labels(df: pd.DataFrame, buy_threshold: float = 0.02, sell_threshold: float = -0.02) -> pd.DataFrame:
    """Convert future returns to BUY/SELL/HOLD signals."""
    logger.info(f"Adding signal labels with buy_threshold={buy_threshold}, sell_threshold={sell_threshold}")
    conditions = [
        df["Future_5D_Return"] >= buy_threshold,
        df["Future_5D_Return"] <= sell_threshold
    ]
    choices = ["BUY", "SELL"]
    df["Signal_Label"] = np.select(conditions, choices, default="HOLD")
    return df


def add_directional_labels(df: pd.DataFrame, threshold: float = 0.001) -> pd.DataFrame:
    """Add UP/DOWN/NO_CHANGE directional labels."""
    logger.info(f"Adding directional labels with threshold={threshold}")
    conditions = [
        (df["Future_5D_Return"] > threshold),
        (df["Future_5D_Return"] < -threshold)
    ]
    choices = [1, -1]
    df["Directional_Label"] = pd.Series(
        pd.Categorical.from_codes(
            np.select(conditions, choices, default=0),
            categories=[-1, 0, 1],
            ordered=False
        ),
        index=df.index
    ).map({-1: "DOWN", 0: "NO_CHANGE", 1: "UP"})
    return df


def add_volatility_aware_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Add volatility-adjusted signals using ATR ratio."""
    logger.info("Adding volatility-aware signals")
    if "ATR_14" in df.columns:
        df["ATR_Ratio"] = df["ATR_14"] / df["Close"]
        df["Volatility_Adjusted_Return"] = df["Future_5D_Return"] / df["ATR_Ratio"]
        df["Volatility_Adjusted_Signal"] = pd.cut(
            df["Volatility_Adjusted_Return"],
            bins=[-999, -0.5, 0.5, 999],
            labels=["SELL", "HOLD", "BUY"]
        )
    else:
        logger.warning("ATR_14 column not found. Skipping volatility-aware signals.")
    return df


def add_time_to_target_labels(df: pd.DataFrame, target_return: float = 0.05, max_days: int = 21) -> pd.DataFrame:
    """Add time-to-target labels using vectorized operations for efficiency."""
    logger.info(f"Adding time-to-target labels with target_return={target_return}, max_days={max_days}")
    
    # Vectorized approach for better performance
    close_prices = df["Close"].values
    n = len(close_prices)
    time_to_target = np.full(n, max_days)
    event_target = np.zeros(n)
    
    # Process in chunks for memory efficiency
    chunk_size = min(1000, n)
    for start_idx in range(0, n, chunk_size):
        end_idx = min(start_idx + chunk_size, n)
        
        for i in range(start_idx, end_idx):
            end_window = min(i + max_days + 1, n)
            if end_window <= i + 1:
                continue
                
            future_prices = close_prices[i:end_window]
            returns = (future_prices[1:] - future_prices[0]) / future_prices[0]
            
            target_hit = np.where(returns >= target_return)[0]
            if len(target_hit) > 0:
                time_to_target[i] = target_hit[0] + 1
                event_target[i] = 1
    
    df["Time_To_Target"] = time_to_target
    df["Event_Target"] = event_target
    return df


def build_labels(df: pd.DataFrame,
                 buy_threshold: float = 0.02,
                 sell_threshold: float = -0.02,
                 include_directional: bool = True,
                 include_volatility_aware: bool = True,
                 include_time_to_target: bool = True,
                 horizons: list = [1, 3, 5, 10, 21]) -> pd.DataFrame:
    """Build comprehensive labels for ML training."""
    logger.info("Building comprehensive labels for ML training")
    df = add_future_returns(df, horizons=horizons)
    df = add_signal_labels(df, buy_threshold=buy_threshold, sell_threshold=sell_threshold)

    if include_directional:
        df = add_directional_labels(df)

    if include_volatility_aware:
        df = add_volatility_aware_signals(df)

    if include_time_to_target:
        df = add_time_to_target_labels(df)

    # Monitor data loss
    before_dropna = len(df)
    df = df.dropna()
    after_dropna = len(df)
    data_loss_percent = ((before_dropna - after_dropna) / before_dropna) * 100 if before_dropna > 0 else 0
    
    logger.info(f"Comprehensive labels built. Shape: {df.shape}")
    logger.info(f"Data loss from label creation: {data_loss_percent:.1f}%")
    
    if data_loss_percent > MAX_DATA_LOSS_PERCENT:
        logger.warning(f"High data loss in label creation: {data_loss_percent:.1f}%")
    
    return df
