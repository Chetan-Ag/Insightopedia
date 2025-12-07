# src/features/feature_builder.py
from __future__ import annotations
import os
import json
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.features.indicators import compute_all_indicators
from src.utils.logger import get_logger
from src.utils.paths import ensure_dir
from configs.settings import DATA_DIR, MAX_DATA_LOSS_PERCENT

logger = get_logger("feature_builder")


# ---------- Configuration ----------
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ensure_dir(PROCESSED_DIR)

FEATURE_VERSION = "1.0.0"

FEATURE_METADATA = {
    # Price features
    "Close": "Closing price",
    "Open": "Opening price",
    "High": "High price",
    "Low": "Low price",
    "Volume": "Trading volume",

    # Technical indicators
    "SMA_20": "Simple Moving Average (20 periods)",
    "EMA_20": "Exponential Moving Average (20 periods)",
    "RSI_14": "Relative Strength Index (14 periods)",
    "MACD": "Moving Average Convergence Divergence",
    "MACD_Signal": "MACD Signal line",
    "MACD_Hist": "MACD Histogram",
    "BB_Middle": "Bollinger Band Middle (20 periods)",
    "BB_Upper": "Bollinger Band Upper (20 periods)",
    "BB_Lower": "Bollinger Band Lower (20 periods)",
    "ATR_14": "Average True Range (14 periods)",
    "OBV": "On Balance Volume",
    "ROC_10": "Rate of Change (10 periods)",
    "ADX_14": "Average Directional Index (14 periods)",
    "MFI_14": "Money Flow Index (14 periods)",

    # Price-based features
    "Return_1D": "1-day percentage return",
    "Return_5D": "5-day percentage return",
    "Return_10D": "10-day percentage return",
    "LogReturn": "Logarithmic return",
    "Volatility_5D": "5-day rolling volatility",
    "Volatility_21D": "21-day rolling volatility",
    "Price_Rel_High_21": "Price relative to 21-day high",
    "Price_Rel_Low_21": "Price relative to 21-day low",
    "Close_EMA20": "Close price EMA (20 periods)",
    "Close_to_EMA20": "Close price relative to EMA20",
    "Lag1_Return": "1-day lagged return",
    "Lag2_Return": "2-day lagged return",
    "Lag3_Return": "3-day lagged return",
    "dow_sin": "Day of week sine encoding",
    "dow_cos": "Day of week cosine encoding",

    # Advanced features
    "Z_Score_20": "20-period rolling Z-score",
    "Rolling_Max_Drawdown_21": "21-period rolling max drawdown",
    "CMF_20": "Chaikin Money Flow (20 periods)",
    "Williams_R_14": "Williams %R (14 periods)",
    "KC_Upper": "Keltner Channel Upper",
    "KC_Lower": "Keltner Channel Lower",
    "KC_Middle": "Keltner Channel Middle",
    "VWAP": "Volume Weighted Average Price"
}


def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    # Basic returns & volatility
    df["Return_1D"] = df["Close"].pct_change()
    df["Return_5D"] = df["Close"].pct_change(5)
    df["Return_10D"] = df["Close"].pct_change(10)
    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))

    # Rolling volatility (std of daily returns)
    df["Volatility_5D"] = df["Return_1D"].rolling(5).std()
    df["Volatility_21D"] = df["Return_1D"].rolling(21).std()

    # Relative price features
    df["Price_Rel_High_21"] = df["Close"] / df["High"].rolling(21).max()
    df["Price_Rel_Low_21"] = df["Close"] / df["Low"].rolling(21).min()

    # Simple momentum / slope features
    df["Close_EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["Close_to_EMA20"] = df["Close"] / df["Close_EMA20"]

    # Lag features (useful for tree models)
    df["Lag1_Return"] = df["Return_1D"].shift(1)
    df["Lag2_Return"] = df["Return_1D"].shift(2)
    df["Lag3_Return"] = df["Return_1D"].shift(3)

    # Time features (cyclical)
    df["day_of_week"] = df.index.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)

    # Advanced features
    # Z-score normalization (rolling)
    df["Z_Score_20"] = (df["Close"] - df["Close"].rolling(20).mean()) / df["Close"].rolling(20).std()

    # Rolling max drawdown
    rolling_max = df["Close"].rolling(window=21, min_periods=1).max()
    df["Rolling_Max_Drawdown_21"] = (df["Close"] - rolling_max) / rolling_max

    # Chaikin Money Flow (CMF)
    money_flow_multiplier = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"])
    money_flow_multiplier = money_flow_multiplier.fillna(0)
    money_flow_volume = money_flow_multiplier * df["Volume"]
    df["CMF_20"] = money_flow_volume.rolling(20).sum() / df["Volume"].rolling(20).sum()

    # Williams %R
    highest_high = df["High"].rolling(14).max()
    lowest_low = df["Low"].rolling(14).min()
    df["Williams_R_14"] = -100 * (highest_high - df["Close"]) / (highest_high - lowest_low)

    # Keltner Channels (simplified version using ATR)
    if "ATR_14" in df.columns:
        df["KC_Upper"] = df["Close_EMA20"] + (2 * df["ATR_14"])
        df["KC_Lower"] = df["Close_EMA20"] - (2 * df["ATR_14"])
        df["KC_Middle"] = df["Close_EMA20"]

    # VWAP (Volume Weighted Average Price) - simplified daily version
    df["VWAP"] = (df["Volume"] * (df["High"] + df["Low"] + df["Close"]) / 3).cumsum() / df["Volume"].cumsum()

    return df


def _impute_features(df: pd.DataFrame, method: str = "ffill") -> pd.DataFrame:
    """
    Minimal deterministic imputation. We prefer forward-fill then backward-fill,
    and finally a tiny constant if still missing.
    Only impute feature columns, not future returns or labels.
    """
    # Identify columns that should NOT be imputed (future returns, labels)
    exclude_cols = [col for col in df.columns if 'Future' in col or 'Label' in col or 'Event' in col or 'Time_To' in col]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    if method == "ffill":
        df[feature_cols] = df[feature_cols].ffill().bfill()
    else:
        df[feature_cols] = df[feature_cols].fillna(0)

    # Replace any remaining NaN in features with tiny constant
    df[feature_cols] = df[feature_cols].fillna(1e-8)
    return df


def _remove_correlated_features(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Remove highly correlated features to reduce multicollinearity.

    Args:
        df: DataFrame with features
        threshold: correlation threshold above which features are removed

    Returns:
        DataFrame with correlated features removed
    """
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    # Compute correlation matrix
    corr_matrix = numeric_df.corr().abs()

    # Get upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Find features with correlation greater than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

    # Drop correlated features
    df_reduced = df.drop(columns=to_drop)

    logger.info(f"Removed {len(to_drop)} correlated features: {to_drop}")
    return df_reduced


def _export_feature_metadata(df: pd.DataFrame, symbol: str, version: str) -> None:
    """
    Export feature metadata to JSON file.

    Args:
        df: features DataFrame
        symbol: stock symbol
        version: feature version
    """
    metadata = {
        "version": version,
        "symbol": symbol,
        "timestamp": datetime.now().isoformat(),
        "feature_count": len(df.columns),
        "row_count": len(df),
        "features": {col: FEATURE_METADATA.get(col, "Custom feature") for col in df.columns}
    }

    # Ensure metadata directory exists
    metadata_dir = os.path.join(DATA_DIR, "metadata")
    ensure_dir(metadata_dir)

    # Export to JSON
    metadata_path = os.path.join(metadata_dir, f"{symbol}_features_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Exported feature metadata to {metadata_path}")


def build_features(df: pd.DataFrame,
                   symbol: Optional[str] = None,
                   cache: bool = True,
                   cache_name: Optional[str] = None,
                   drop_na_final: bool = True,
                   scale: bool = False,
                   remove_correlated: bool = False,
                   correlation_threshold: float = 0.95,
                   export_metadata: bool = False,
                   incremental_update: bool = False,
                   existing_features: Optional[pd.DataFrame] = None,
                   feature_version: str = "1.0.0") -> Union[pd.DataFrame, Pipeline]:
    """
    Production-grade ML feature builder for financial time series.

    Args:
        df: input clean dataframe (DatetimeIndex, Open/High/Low/Close/Volume present)
        symbol: (optional) ticker used to name cache file
        cache: if True, save processed features to data/processed/<symbol>.parquet
        cache_name: optional file name
        drop_na_final: if True drop rows with NaN after all features built.
        scale: if True, return sklearn Pipeline with StandardScaler instead of DataFrame
        remove_correlated: if True, remove features with correlation > correlation_threshold
        correlation_threshold: threshold for correlation-based feature removal (default 0.95)
        export_metadata: if True, export feature metadata to JSON file
        incremental_update: if True, update existing features with new data (requires existing_features)
        existing_features: existing features DataFrame for incremental updates
        feature_version: version string for feature set versioning

    Returns:
        features_df: DataFrame indexed by date with feature columns (floats), or Pipeline if scale=True
    """
    logger.info("Starting feature build")
    if df is None or df.empty:
        raise ValueError("Input df is empty")

    # 1) Compute technical indicators (ensures columns like ATR, RSI, MACD exist)
    df_ind = compute_all_indicators(df)

    # 2) Add price-based features
    df_feat = _add_price_features(df_ind)

    # 3) Impute missing safely
    df_feat = _impute_features(df_feat, method="ffill")

    # 4) Final housekeeping: drop rows with NaN produced by long lookbacks if requested
    if drop_na_final:
        before = len(df_feat)
        df_feat = df_feat.dropna()
        after = len(df_feat)
        data_loss_percent = ((before - after) / before) * 100 if before > 0 else 0
        logger.info(f"Dropped {before-after} rows ({data_loss_percent:.1f}%) due to lookback windows")
        
        # Warn if data loss is excessive
        if data_loss_percent > MAX_DATA_LOSS_PERCENT:
            logger.warning(f"High data loss: {data_loss_percent:.1f}% > {MAX_DATA_LOSS_PERCENT}% threshold")

    # 5) Keep deterministic column order (sort by name or user-defined)
    # Put target-looking columns at the end if present
    cols = sorted([c for c in df_feat.columns if c not in ["Close", "Open", "High", "Low", "Volume"]])
    # ensure base price columns first
    ordered_cols = ["Close", "Open", "High", "Low", "Volume"] + cols
    ordered_cols = [c for c in ordered_cols if c in df_feat.columns]  # filter missing
    df_feat = df_feat[ordered_cols]

    # 6) Optionally remove correlated features
    if remove_correlated:
        df_feat = _remove_correlated_features(df_feat, threshold=correlation_threshold)

    # 7) Optionally handle incremental updates
    if incremental_update and existing_features is not None:
        # Find new dates not in existing features
        new_dates = df_feat.index.difference(existing_features.index)
        if len(new_dates) > 0:
            new_features = df_feat.loc[new_dates]
            df_feat = pd.concat([existing_features, new_features]).sort_index()
            logger.info(f"Added {len(new_dates)} new rows via incremental update")
        else:
            df_feat = existing_features
            logger.info("No new data to update")

    # 9) Optionally export metadata
    if export_metadata and symbol:
        _export_feature_metadata(df_feat, symbol, feature_version)

    # 10) Optionally cache
    if cache and symbol:
        fname = cache_name or f"{symbol}_features.parquet"
        out_path = os.path.join(PROCESSED_DIR, fname)
        df_feat.to_parquet(out_path, index=True)
        logger.info(f"Saved processed features to {out_path}")

    # 11) Optionally return pipeline with scaling
    if scale:
        # Create a pipeline that includes scaling
        # Note: Pipeline expects 2D array, so we need to handle DataFrame properly
        from sklearn.base import BaseEstimator, TransformerMixin

        class DataFrameSelector(BaseEstimator, TransformerMixin):
            def __init__(self, columns=None):
                self.columns = columns

            def fit(self, X, y=None):
                return self

            def transform(self, X):
                if isinstance(X, pd.DataFrame):
                    if self.columns:
                        return X[self.columns].values
                    else:
                        return X.values
                return X

        # Select feature columns (exclude OHLCV if they shouldn't be scaled)
        feature_cols = [c for c in df_feat.columns if c not in ["Close", "Open", "High", "Low", "Volume"]]
        pipeline = Pipeline([
            ('selector', DataFrameSelector(columns=feature_cols)),
            ('scaler', StandardScaler())
        ])
        logger.info("Returning sklearn Pipeline with StandardScaler")
        return pipeline
    else:
        logger.info(f"Feature build complete. Shape={df_feat.shape}")
        return df_feat
