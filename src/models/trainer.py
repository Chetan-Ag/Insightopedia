import os
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from datetime import datetime
import hashlib
import warnings
from typing import Dict, List, Tuple, Any

from src.models.preprocessor import Preprocessor
from src.models.model_registry import save_model
from src.utils.logger import get_logger
from src.utils.paths import ensure_dir
from configs.settings import DATA_DIR

logger = get_logger(__name__, logfile="trainer.log")

# Suppress warnings for cleaner logs
warnings.filterwarnings("ignore", category=UserWarning)


class LightGBMClassifierWrapper(BaseEstimator, ClassifierMixin):
    """Wrapper for LightGBM Booster to work with sklearn calibration."""

    def __init__(self, booster):
        self.booster = booster

    def fit(self, X, y):
        # Already fitted
        return self

    def predict_proba(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)


def load_training_data(symbol: str) -> pd.DataFrame:
    """
    Load processed features and labels from parquet file.

    Args:
        symbol (str): Stock symbol, e.g., 'AAPL'.

    Returns:
        pd.DataFrame: DataFrame with features and labels.

    Raises:
        FileNotFoundError: If the parquet file doesn't exist.
    """
    file_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Processed data file not found: {file_path}")

    df = pd.read_parquet(file_path)
    logger.info(f"Loaded training data for {symbol}: {df.shape[0]} rows, {df.shape[1]} columns")

    # Safety checks
    if df.shape[0] < 100:
        raise ValueError(f"Dataset too small for training: {df.shape[0]} rows. Need at least 100.")

    required_labels = ["Signal_Label", "Future_5D_Return", "Time_To_Target"]
    missing_labels = [label for label in required_labels if label not in df.columns]
    if missing_labels:
        raise ValueError(f"Missing required labels: {missing_labels}")

    nan_count = df.isnull().sum().sum()
    if nan_count > 0:
        logger.warning(f"Dataset contains {nan_count} NaN values. Dropping rows with NaNs.")
        df = df.dropna()

    if df.shape[0] < 50:
        raise ValueError(f"After dropping NaNs, dataset too small: {df.shape[0]} rows.")

    return df


def train_val_split(X: pd.DataFrame, y: pd.Series, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform time-series safe train/validation split.

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Labels.
        train_ratio (float): Ratio for training set (default 0.8).

    Returns:
        Tuple: X_train, X_val, y_train, y_val.
    """
    split_idx = int(len(X) * train_ratio)
    X_train = X.iloc[:split_idx]
    X_val = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_val = y.iloc[split_idx:]

    logger.info(f"Train/val split: Train {X_train.shape[0]} rows, Val {X_val.shape[0]} rows")
    return X_train, X_val, y_train, y_val


def prepare_features(X_train: pd.DataFrame, X_val: pd.DataFrame, preprocessor_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, Preprocessor]:
    """
    Prepare features using preprocessor: fit on train, transform train and val.

    Args:
        X_train (pd.DataFrame): Training features.
        X_val (pd.DataFrame): Validation features.
        preprocessor_path (str, optional): Path to load existing preprocessor (relative to DATA_DIR).

    Returns:
        Tuple: X_train_processed, X_val_processed, preprocessor.
    """
    loaded = False
    if preprocessor_path:
        full_path = os.path.join(DATA_DIR, preprocessor_path)
        if os.path.exists(full_path):
            preprocessor = Preprocessor.load(full_path)
            loaded = True
            logger.info(f"Loaded existing preprocessor from {full_path}")
        else:
            logger.warning(f"Preprocessor path {full_path} not found, fitting new")

    if not loaded:
        preprocessor = Preprocessor()
        logger.info("Fitting new preprocessor")

    if loaded:
        X_train_processed = preprocessor.transform(X_train)
    else:
        X_train_processed = preprocessor.fit_transform(X_train)

    X_val_processed = preprocessor.transform(X_val)

    logger.info(f"Features prepared: {X_train_processed.shape[1]} columns")
    return X_train_processed, X_val_processed, preprocessor


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_type: str) -> Dict[str, float]:
    """
    Compute evaluation metrics based on model type.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels/values.
        model_type (str): 'classification', 'regression', 'quantile', 'survival'.

    Returns:
        Dict: Metrics dictionary.
    """
    metrics = {}

    if model_type == "classification":
        y_pred_class = np.argmax(y_pred, axis=1) if y_pred.ndim > 1 else y_pred
        metrics["accuracy"] = accuracy_score(y_true, y_pred_class)
        metrics["f1"] = f1_score(y_true, y_pred_class, average="weighted")
        metrics["precision"] = precision_score(y_true, y_pred_class, average="weighted")
        metrics["recall"] = recall_score(y_true, y_pred_class, average="weighted")
        if y_pred.ndim > 1:
            try:
                metrics["roc_auc"] = roc_auc_score(y_true, y_pred, multi_class="ovr")
            except:
                metrics["roc_auc"] = 0.5

    elif model_type == "regression":
        metrics["mae"] = mean_absolute_error(y_true, y_pred)
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics["r2"] = r2_score(y_true, y_pred)
        metrics["mape"] = mean_absolute_percentage_error(y_true, y_pred)

    elif model_type == "quantile":
        # For individual quantile models, y_pred is 1D
        if y_pred.ndim == 1:
            metrics["mae"] = mean_absolute_error(y_true, y_pred)
        # For combined quantile predictions (n_samples, 3)
        elif y_pred.ndim > 1 and y_pred.shape[1] == 3:
            q05, q50, q95 = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]
            metrics["q05_mae"] = mean_absolute_error(y_true, q05)
            metrics["q50_mae"] = mean_absolute_error(y_true, q50)
            metrics["q95_mae"] = mean_absolute_error(y_true, q95)
            # Coverage
            metrics["q05_coverage"] = np.mean(y_true >= q05)
            metrics["q95_coverage"] = np.mean(y_true <= q95)
        else:
            metrics["mae"] = mean_absolute_error(y_true, y_pred)

    elif model_type == "survival":
        # For survival, use concordance index if available
        try:
            from lifelines.utils import concordance_index
            metrics["concordance_index"] = concordance_index(y_true, y_pred)
        except:
            metrics["mae"] = mean_absolute_error(y_true, y_pred)

    return metrics


def train_classification(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict]:
    """
    Train LightGBM classifier for BUY/HOLD/SELL signals.

    Args:
        X_train, y_train, X_val, y_val: Training and validation data.

    Returns:
        Tuple: Trained model, metrics dict.
    """
    logger.info("Training classification model")

    # Encode labels
    label_mapping = {"SELL": 0, "HOLD": 1, "BUY": 2}
    y_train_encoded = y_train.map(label_mapping).astype(int)
    y_val_encoded = y_val.map(label_mapping).astype(int)

    # Check class distribution
    class_counts = y_train_encoded.value_counts()
    logger.info(f"Class distribution: {class_counts.to_dict()}")
    
    # LightGBM parameters with class balancing
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "is_unbalance": True,  # Handle class imbalance
        "seed": 42,
        "verbose": -1
    }

    train_data = lgb.Dataset(X_train, label=y_train_encoded)
    val_data = lgb.Dataset(X_val, label=y_val_encoded, reference=train_data)

    callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=callbacks
    )

    # Predictions
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred_class = np.argmax(y_pred_proba, axis=1)

    # Calibrate probabilities using isotonic regression
    logger.info("Calibrating classifier probabilities")
    from sklearn.calibration import CalibratedClassifierCV
    wrapped_model = LightGBMClassifierWrapper(model)
    wrapped_model.classes_ = np.array([0,1,2])   # ensure calibrator knows classes
    calibrated_model = CalibratedClassifierCV(wrapped_model, method="isotonic", cv="prefit")
    calibrated_model.fit(X_val, y_val_encoded)

    # Get calibrated predictions
    y_pred_proba_calibrated = calibrated_model.predict_proba(X_val)

    metrics = compute_metrics(y_val_encoded.values, y_pred_proba_calibrated, "classification")
    logger.info(f"Classification metrics (calibrated): {metrics}")

    return calibrated_model, metrics


def train_regression(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, horizons: List[int] = [1, 3, 5, 10, 21]) -> Tuple[Any, Dict]:
    """
    Train LightGBM regressor for future returns.

    Args:
        X_train, y_train, X_val, y_val: Training and validation data.
        horizons: List of horizons to train for.

    Returns:
        Tuple: Trained model, metrics dict.
    """
    logger.info(f"Training regression model for horizons: {horizons}")

    # Assume y_train/y_val are the target series
    y_train_reg = y_train
    y_val_reg = y_val

    params = {
        "objective": "regression",
        "metric": "mae",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "seed": 42,
        "verbose": -1
    }

    train_data = lgb.Dataset(X_train, label=y_train_reg)
    val_data = lgb.Dataset(X_val, label=y_val_reg, reference=train_data)

    callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=callbacks
    )

    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    metrics = compute_metrics(y_val_reg.values, y_pred, "regression")
    logger.info(f"Regression metrics: {metrics}")

    return model, metrics


def train_quantile_models(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Dict[str, Any], Dict[str, Dict]]:
    """
    Train quantile regression models for q05, q50, q95.

    Args:
        X_train, y_train, X_val, y_val: Training and validation data.

    Returns:
        Tuple: Dict of trained models, dict of metrics per quantile.
    """
    logger.info("Training quantile regression models")

    # Assume y_train/y_val are the target series
    y_train_reg = y_train
    y_val_reg = y_val

    quantiles = [0.05, 0.5, 0.95]
    models = {}
    metrics = {}

    for q in quantiles:
        logger.info(f"Training quantile {q}")
        params = {
            "objective": "quantile",
            "alpha": q,
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "seed": 42,
            "verbose": -1
        }

        train_data = lgb.Dataset(X_train, label=y_train_reg)
        val_data = lgb.Dataset(X_val, label=y_val_reg, reference=train_data)

        callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=["train", "val"],
            callbacks=callbacks
        )

        y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        quantile_metrics = compute_metrics(y_val_reg.values, y_pred, "quantile")  # Use quantile-specific metrics
        quantile_metrics["quantile"] = q

        models[f"q{int(q*100):02d}"] = model
        metrics[f"q{int(q*100):02d}"] = quantile_metrics

    logger.info(f"Quantile models trained: {list(models.keys())}")

    return models, metrics


def train_survival_model(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, symbol: str) -> Tuple[Any, Dict]:
    """
    Train survival model for time-to-target using Cox Proportional Hazards.

    Args:
        X_train, y_train, X_val, y_val: Training and validation data.

    Returns:
        Tuple: Trained model, metrics dict.
    """
    logger.info("Training survival model")

    # For survival, we need event indicator (whether target was hit)
    # Load the event indicator from the processed data
    df = load_training_data(symbol)
    event_train = df.loc[y_train.index, "Event_Target"].astype(bool)
    event_val = df.loc[y_val.index, "Event_Target"].astype(bool)
    duration_train = y_train
    duration_val = y_val

    try:
        from lifelines import CoxPHFitter
        # Prepare data for Cox model
        train_data = X_train.copy()
        train_data['duration'] = duration_train
        train_data['event'] = event_train

        cph = CoxPHFitter()
        cph.fit(train_data, duration_col='duration', event_col='event')

        # Predictions (partial hazard)
        y_pred = cph.predict_partial_hazard(X_val)
        metrics = compute_metrics(duration_val.values, y_pred.values, "survival")
        logger.info(f"Survival metrics: {metrics}")

        return cph, metrics
    except ImportError:
        logger.warning("lifelines not available, using simplified regression")
        # Fallback to regression
        params = {
            "objective": "regression",
            "metric": "mae",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "seed": 42,
            "verbose": -1
        }

        train_data = lgb.Dataset(X_train, label=duration_train)
        val_data = lgb.Dataset(X_val, label=duration_val, reference=train_data)

        callbacks = [lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=["train", "val"],
            callbacks=callbacks
        )

        y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        metrics = compute_metrics(duration_val.values, y_pred, "survival")
        logger.info(f"Survival metrics (fallback): {metrics}")

        return model, metrics


def save_model_to_registry(model: Any, metadata: Dict, symbol: str, model_type: str):
    """
    Save model to registry with metadata.

    Args:
        model: Trained model.
        metadata (Dict): Metadata dictionary.
        symbol (str): Stock symbol.
        model_type (str): Model type.
    """
    try:
        save_model(model, metadata, symbol, model_type)
        logger.info(f"Model saved to registry: {symbol}/{model_type}")
    except Exception as e:
        logger.error(f"Failed to save model: {e}")
        raise


def train_all_models(symbol: str, train_df: pd.DataFrame = None, test_df: pd.DataFrame = None, 
                    preprocessor: Preprocessor = None, feature_cols: list = None):
    """
    Train all models for a given symbol.
    
    Args:
        symbol: Stock symbol
        train_df: Training data (if None, loads from parquet)
        test_df: Test data (if None, uses train_df split)
        preprocessor: Fitted preprocessor (if None, fits new one)
        feature_cols: Feature column names (if None, auto-detects)
    """
    logger.info(f"Starting training for {symbol}")

    # Load data if not provided
    if train_df is None:
        df = load_training_data(symbol)
        label_cols = [
            "Signal_Label", "Directional_Label", "Volatility_Adjusted_Signal",
            "Future_1D_Return", "Future_3D_Return", "Future_5D_Return", "Future_10D_Return", "Future_21D_Return",
            "Time_To_Target", "Event_Target", "ATR_Ratio", "Volatility_Adjusted_Return"
        ]
        if feature_cols is None:
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in feature_cols if c not in label_cols]
        X = df[feature_cols]
        y_class = df["Signal_Label"]
        y_reg = df["Future_5D_Return"]
        y_time = df["Time_To_Target"]
        
        # Train/val split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_class_train, y_class_val = y_class.iloc[:split_idx], y_class.iloc[split_idx:]
        y_reg_train, y_reg_val = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
        y_time_train, y_time_val = y_time.iloc[:split_idx], y_time.iloc[split_idx:]
    else:
        # Use provided train/test split
        label_cols = [
            "Signal_Label", "Directional_Label", "Volatility_Adjusted_Signal",
            "Future_1D_Return", "Future_3D_Return", "Future_5D_Return", "Future_10D_Return", "Future_21D_Return",
            "Time_To_Target", "Event_Target", "ATR_Ratio", "Volatility_Adjusted_Return"
        ]
        if feature_cols is None:
            feature_cols = [c for c in train_df.columns if c not in label_cols]
        
        X_train = train_df[feature_cols]
        y_class_train = train_df["Signal_Label"]
        y_reg_train = train_df["Future_5D_Return"]
        y_time_train = train_df["Time_To_Target"]
        
        if test_df is not None:
            X_val = test_df[feature_cols]
            y_class_val = test_df["Signal_Label"]
            y_reg_val = test_df["Future_5D_Return"]
            y_time_val = test_df["Time_To_Target"]
        else:
            # Use last 20% of train as validation
            split_idx = int(len(X_train) * 0.8)
            X_val = X_train.iloc[split_idx:]
            X_train = X_train.iloc[:split_idx]
            y_class_val = y_class_train.iloc[split_idx:]
            y_class_train = y_class_train.iloc[:split_idx]
            y_reg_val = y_reg_train.iloc[split_idx:]
            y_reg_train = y_reg_train.iloc[:split_idx]
            y_time_val = y_time_train.iloc[split_idx:]
            y_time_train = y_time_train.iloc[:split_idx]

    # Prepare features
    if preprocessor is None:
        X_train_proc, X_val_proc, preprocessor = prepare_features(X_train, X_val)
        # Save preprocessor
        preproc_rel = f"models/{symbol}/preprocessor.joblib"
        preprocessor.save(preproc_rel)  # save() will add DATA_DIR
    else:
        # Use provided preprocessor
        X_train_proc = preprocessor.transform(X_train)
        X_val_proc = preprocessor.transform(X_val)
        preproc_rel = f"models/{symbol}/preprocessor.joblib"

    # Train models
    models_and_metrics = {}

    # Classification
    model_class, metrics_class = train_classification(X_train_proc, y_class_train, X_val_proc, y_class_val)
    models_and_metrics["classification"] = (model_class, metrics_class)

    # Regression
    model_reg, metrics_reg = train_regression(X_train_proc, y_reg_train, X_val_proc, y_reg_val)
    models_and_metrics["regression"] = (model_reg, metrics_reg)

    # Quantile - returns dict of models and dict of metrics
    quantile_models, quantile_metrics = train_quantile_models(X_train_proc, y_reg_train, X_val_proc, y_reg_val)
    for q_key, q_model in quantile_models.items():
        models_and_metrics[f"quantile_{q_key}"] = (q_model, quantile_metrics[q_key])

    # Survival
    model_survival, metrics_survival = train_survival_model(X_train_proc, y_time_train, X_val_proc, y_time_val, symbol)
    models_and_metrics["survival"] = (model_survival, metrics_survival)

    # Save all models
    trained_at = datetime.utcnow().strftime("%Y-%m-%d")
    feature_hash = hashlib.md5(str(sorted(feature_cols)).encode()).hexdigest()

    logger.info(f"models_and_metrics keys: {list(models_and_metrics.keys())}")

    for model_type, (model, metrics) in models_and_metrics.items():
        # Compute model hash and size
        import pickle
        model_bytes = pickle.dumps(model)
        model_hash = hashlib.sha256(model_bytes).hexdigest()
        model_size_mb = len(model_bytes) / (1024 * 1024)

        # Determine hyperparameters based on model type
        if model_type == "classification":
            hyperparams = {
                "objective": "multiclass",
                "boosting_type": "gbdt",
                "num_leaves": 31,
                "learning_rate": 0.05,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
            }
            label_mapping = {"SELL": 0, "HOLD": 1, "BUY": 2}
        elif model_type.startswith("quantile_"):
            q_value = float(model_type.split("_")[1][1:]) / 100  # Extract quantile from "quantile_q05" -> 0.05
            hyperparams = {
                "objective": "quantile",
                "alpha": q_value,
                "boosting_type": "gbdt",
                "num_leaves": 31,
                "learning_rate": 0.05,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
            }
            label_mapping = None
        else:
            hyperparams = {
                "objective": "regression",
                "boosting_type": "gbdt",
                "num_leaves": 31,
                "learning_rate": 0.05,
                "feature_fraction": 0.9,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
            }
            label_mapping = None

        metadata = {
            "symbol": symbol,
            "model_type": model_type,
            "version": datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"),  # Will be overridden by save_model
            "trained_at": trained_at,
            "metrics": metrics,
            "hyperparameters": hyperparams,
            "feature_columns": feature_cols,
            "feature_hash": feature_hash,
            "preprocessor_path": preproc_rel,
            "pipeline": f"lgbm_{model_type}",
            "model_size_mb": model_size_mb,
            "model_hash": model_hash,
            "schema_version": 1,
            "label_mapping": label_mapping,
        }
        save_model_to_registry(model, metadata, symbol, model_type)

    logger.info(f"Training completed for {symbol}")
    return feature_cols
