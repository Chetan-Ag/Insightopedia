import time
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from configs.settings import DATA_DIR, DEFAULT_PERIOD, DEFAULT_INTERVAL
from src.utils.paths import ensure_dir
from src.utils.logger import get_logger

logger = get_logger("data_fetcher", logfile="fetcher.log")

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds


def flatten_columns(df):
    """
    Fixes MultiIndex columns returned by Yahoo Finance.
    Converts ('Open','') → 'Open'
    Converts ('High','Adj') → 'High_Adj'
    """
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(c) for c in col if c]) for col in df.columns]
    return df


def normalize_ohlc_columns(df):
    """Normalize all OHLC column names to: Open, High, Low, Close, Volume"""
    rename_map = {}

    for col in df.columns:
        c = col.lower()

        if "open" in c:
            rename_map[col] = "Open"
        elif "high" in c:
            rename_map[col] = "High"
        elif "low" in c:
            rename_map[col] = "Low"
        elif "close" in c and "adj" not in c:
            rename_map[col] = "Close"
        elif "volume" in c:
            rename_map[col] = "Volume"

    df = df.rename(columns=rename_map)
    return df


def repair_ohlc(df):
    """Ensure High >= max(Open,Low,Close) and Low <= min(Open,Low,Close)"""
    if {"Open", "High", "Low", "Close"}.issubset(df.columns):
        df["TrueLow"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
        df["TrueHigh"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
        df["Low"] = df["TrueLow"]
        df["High"] = df["TrueHigh"]
        df.drop(columns=["TrueLow", "TrueHigh"], inplace=True)
    return df


def validate_ticker(symbol: str) -> bool:
    """Validate if ticker exists and has sufficient data."""
    try:
        ticker = yf.Ticker(symbol)
        # Try to fetch a small amount of data to verify ticker exists
        hist = ticker.history(period="5d", interval="1d")
        return hist is not None and not hist.empty and len(hist) > 0
    except Exception as e:
        logger.warning(f"Ticker validation failed for {symbol}: {e}")
        return False


def get_optimal_period(symbol: str) -> str:
    """Get optimal data period based on stock listing date."""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="max", interval="1d")
        if hist is None or hist.empty:
            return DEFAULT_PERIOD
        if len(hist) < 200:
            return "max"
        elif len(hist) < 1000:
            return "2y"
        else:
            return DEFAULT_PERIOD
    except Exception as e:
        logger.warning(f"Could not determine optimal period for {symbol}: {e}")
        return DEFAULT_PERIOD


def fetch_stock(symbol: str):
    logger.info(f"Fetching data for {symbol} ...")
    ensure_dir(DATA_DIR)

    # Validate ticker first
    if not validate_ticker(symbol):
        logger.error(f"Invalid or delisted ticker: {symbol}")
        return None

    # Get optimal period
    period = get_optimal_period(symbol)
    logger.info(f"Using period: {period} for {symbol}")

    df = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = yf.download(
                symbol,
                period=period,
                interval=DEFAULT_INTERVAL,
                auto_adjust=False,
                progress=False,
                threads=False,
                timeout=30
            )

            if df is not None and not df.empty and len(df) >= 200:
                break
            else:
                logger.warning(f"Insufficient data: {len(df) if df is not None else 0} rows")

        except Exception as e:
            logger.error(f"Attempt {attempt} error: {e}")

        if attempt < MAX_RETRIES:
            logger.warning(f"Attempt {attempt} failed. Retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)

    if df is None or df.empty:
        logger.error(f"All attempts failed for {symbol}")
        return None

    # Fix MultiIndex columns
    df = flatten_columns(df)

    # Normalize OHLCV column names
    df = normalize_ohlc_columns(df)

    # Repair broken OHLC values
    df = repair_ohlc(df)

    # Ensure DatetimeIndex
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df.dropna()

    # Save final outputs
    csv_path = f"{DATA_DIR}/{symbol}.csv"
    parquet_path = f"{DATA_DIR}/{symbol}.parquet"

    df.to_csv(csv_path)
    df.to_parquet(parquet_path, engine="pyarrow", index=True)

    logger.info(f"Saved CSV to {csv_path}")
    logger.info(f"Saved Parquet to {parquet_path}")
    logger.info(f"Successfully fetched {symbol}")

    return df
