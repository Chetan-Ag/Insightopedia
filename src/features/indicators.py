import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("indicators", logfile="indicators.log")


def sma(df, window=20, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    df[f'SMA_{window}'] = df[column].rolling(window=window).mean()
    return df


def ema(df, window=20, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    df[f'EMA_{window}'] = df[column].ewm(span=window, adjust=False).mean()
    return df


def rsi(df, window=14, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    delta = df[column].diff()
    gain = delta.where(delta > 0, 0).ewm(span=window, adjust=False).mean()
    loss = -delta.where(delta < 0, 0).ewm(span=window, adjust=False).mean()
    rs = gain / loss
    df[f'RSI_{window}'] = 100 - (100 / (1 + rs))
    return df


def macd(df, fast=12, slow=26, signal=9, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    ema_fast = df[column].ewm(span=fast, adjust=False).mean()
    ema_slow = df[column].ewm(span=slow, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    return df


def bollinger_bands(df, window=20, num_std=2, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    sma = df[column].rolling(window=window).mean()
    std = df[column].rolling(window=window).std()
    df['BB_Middle'] = sma
    df['BB_Upper'] = sma + (std * num_std)
    df['BB_Lower'] = sma - (std * num_std)
    return df


def atr(df, window=14):
    required_cols = ['High', 'Low', 'Close']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift(1))
    low_close = np.abs(df['Low'] - df['Close'].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df[f'ATR_{window}'] = true_range.rolling(window=window).mean()
    return df


def obv(df, column='Close', volume='Volume'):
    if column not in df.columns or volume not in df.columns:
        raise ValueError(f"Columns '{column}' and '{volume}' not found in DataFrame.")
    price_diff = df[column].diff()
    obv_values = (price_diff > 0).astype(int) * df[volume] - (price_diff < 0).astype(int) * df[volume]
    df['OBV'] = obv_values.cumsum()
    return df


def roc(df, window=10, column='Close'):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    df[f'ROC_{window}'] = ((df[column] - df[column].shift(window)) / df[column].shift(window)) * 100
    return df


def donchian_channels(df, window=20):
    required_cols = ['High', 'Low']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
    df['Donchian_Upper'] = df['High'].rolling(window=window).max()
    df['Donchian_Lower'] = df['Low'].rolling(window=window).min()
    df['Donchian_Middle'] = (df['Donchian_Upper'] + df['Donchian_Lower']) / 2
    return df


def mfi(df, window=14):
    required_cols = ['High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    money_flow = typical_price * df['Volume']
    positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
    negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
    positive_mf = positive_flow.rolling(window=window).sum()
    negative_mf = negative_flow.rolling(window=window).sum()
    money_ratio = positive_mf / negative_mf
    money_ratio.replace([np.inf, -np.inf], np.nan, inplace=True)
    df[f'MFI_{window}'] = 100 - (100 / (1 + money_ratio))
    return df


def adx(df, window=14):
    df = df.copy()
    required_cols = ['High', 'Low', 'Close']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
    tr = pd.concat([
        df['High'] - df['Low'],
        np.abs(df['High'] - df['Close'].shift(1)),
        np.abs(df['Low'] - df['Close'].shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=window).mean()
    # Safeguard against division by zero
    atr_safe = atr.replace(0, np.nan).ffill().fillna(1e-8)
    dm_plus = np.where((df['High'] - df['High'].shift(1)) > (df['Low'].shift(1) - df['Low']), df['High'] - df['High'].shift(1), 0)
    dm_minus = np.where((df['Low'].shift(1) - df['Low']) > (df['High'] - df['High'].shift(1)), df['Low'].shift(1) - df['Low'], 0)
    dm_plus = np.ravel(dm_plus)  # Flatten to 1D
    dm_minus = np.ravel(dm_minus)  # Flatten to 1D
    di_plus = 100 * (pd.Series(dm_plus, index=df.index).rolling(window=window).mean() / atr_safe)
    di_minus = 100 * (pd.Series(dm_minus, index=df.index).rolling(window=window).mean() / atr_safe)
    # Safeguard denominator
    denominator = di_plus + di_minus
    denominator = denominator.replace(0, np.nan).fillna(1e-8)
    dx = 100 * np.abs(di_plus - di_minus) / denominator
    df[f'ADX_{window}'] = dx.rolling(window=window).mean()
    return df


def compute_all_indicators(df):
    initial_rows = len(df)
    df = sma(df, 20)
    df = ema(df, 20)
    df = rsi(df, 14)
    df = macd(df)
    df = bollinger_bands(df, 20)
    df = atr(df, 14)
    df = obv(df)
    df = roc(df, 10)
    df = adx(df, 14)
    df = mfi(df, 14)

    # Note: Keeping NaN values for now - will be handled in feature-builder stage
    # This preserves more training rows
    after_rows = len(df)
    logger.info(f"Computed indicators for {after_rows} rows (NaN handling deferred).")
    return df.copy()
