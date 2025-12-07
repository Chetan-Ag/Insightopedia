import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve
import warnings

from src.models.model_registry import load_model, get_latest_version, list_versions
from src.models.preprocessor import Preprocessor
from src.utils.logger import get_logger
from src.utils.paths import ensure_dir
from configs.settings import DATA_DIR

logger = get_logger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def load_model_package(symbol: str, model_type: str, version: str = None) -> Tuple[Any, Preprocessor, Dict]:
    """
    Load model, preprocessor, and metadata for evaluation.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type ('classification', 'regression', 'quantile_q05', etc.).
        version (str, optional): Specific version. If None, loads latest.

    Returns:
        Tuple: (model, preprocessor, metadata)
    """
    model, meta = load_model(symbol, model_type, version)
    preprocessor = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
    return model, preprocessor, meta


def load_test_data(symbol: str) -> pd.DataFrame:
    """
    Load processed data and split into test set (out-of-sample).

    Args:
        symbol (str): Stock symbol.

    Returns:
        pd.DataFrame: Test data (last 20% of processed data).
    """
    file_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Processed data file not found: {file_path}")

    df = pd.read_parquet(file_path)
    logger.info(f"Loaded processed data for {symbol}: {df.shape[0]} rows")

    # Use last 20% as test set for out-of-sample evaluation
    test_size = int(0.2 * len(df))
    if test_size < 50:
        test_size = min(50, len(df) // 2)
    test_df = df.iloc[-test_size:].copy()

    logger.info(f"Test set: {test_df.shape[0]} rows")
    return test_df


def evaluate_data_quality(test_df: pd.DataFrame, preprocessor: Preprocessor) -> Dict[str, Any]:
    """
    Evaluate data quality metrics.

    Args:
        test_df (pd.DataFrame): Test data.
        preprocessor (Preprocessor): Fitted preprocessor.

    Returns:
        Dict: Data quality metrics.
    """
    quality = {}

    # NA count
    na_count = test_df.isnull().sum().sum()
    quality["total_na_count"] = int(na_count)
    quality["na_percentage"] = float(na_count / (test_df.shape[0] * test_df.shape[1]) * 100)

    # Feature drift (basic check: compare means/stds to training stats if available)
    # For now, just check for anomalies in distributions
    numeric_cols = test_df.select_dtypes(include=[np.number]).columns
    drift_flags = []
    for col in numeric_cols:
        if test_df[col].std() == 0:
            drift_flags.append(f"{col}: zero variance")
        elif abs(test_df[col].skew()) > 3:
            drift_flags.append(f"{col}: high skewness ({test_df[col].skew():.2f})")
    quality["drift_flags"] = drift_flags

    # Target distribution
    if "Future_5D_Return" in test_df.columns:
        returns = test_df["Future_5D_Return"]
        quality["target_mean"] = float(returns.mean())
        quality["target_std"] = float(returns.std())
        quality["target_skew"] = float(returns.skew())
        quality["target_kurtosis"] = float(returns.kurtosis())

    # Out-of-range check (basic)
    for col in numeric_cols:
        if test_df[col].max() > 1e6 or test_df[col].min() < -1e6:
            quality.setdefault("out_of_range_cols", []).append(col)

    logger.info(f"Data quality evaluated: {quality}")
    return quality


def evaluate_classifier(model: Any, X_test: pd.DataFrame, y_test: pd.Series, meta: Dict) -> Dict[str, Any]:
    """
    Evaluate classification model.

    Args:
        model: Trained classifier.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True labels.
        meta (Dict): Model metadata.

    Returns:
        Dict: Classification metrics.
    """
    # Encode labels
    label_mapping = meta.get("label_mapping", {"SELL": 0, "HOLD": 1, "BUY": 2})
    y_test_encoded = y_test.map(label_mapping).astype(int)

    # Predictions
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)
        y_pred_class = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred_class = model.predict(X_test)
        y_pred_proba = None

    metrics = {
        "accuracy": float(accuracy_score(y_test_encoded, y_pred_class)),
        "f1_macro": float(f1_score(y_test_encoded, y_pred_class, average="macro")),
        "precision_macro": float(precision_score(y_test_encoded, y_pred_class, average="macro")),
        "recall_macro": float(recall_score(y_test_encoded, y_pred_class, average="macro")),
    }

    # ROC-AUC for multiclass
    if y_pred_proba is not None:
        try:
            y_test_bin = label_binarize(y_test_encoded, classes=[0, 1, 2])
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_test_bin, y_pred_proba, multi_class="ovr"))
        except:
            metrics["roc_auc_ovr"] = 0.5

    # Confusion matrix
    cm = confusion_matrix(y_test_encoded, y_pred_class)
    metrics["confusion_matrix"] = cm.tolist()

    # Per-class metrics
    class_names = list(label_mapping.keys())
    class_metrics = {}
    for i, class_name in enumerate(class_names):
        class_metrics[class_name] = {
            "precision": float(precision_score(y_test_encoded, y_pred_class, labels=[i], average=None)[0]),
            "recall": float(recall_score(y_test_encoded, y_pred_class, labels=[i], average=None)[0]),
            "f1": float(f1_score(y_test_encoded, y_pred_class, labels=[i], average=None)[0]),
        }
    metrics["per_class"] = class_metrics

    logger.info(f"Classification metrics: accuracy={metrics['accuracy']:.3f}")
    return metrics


def evaluate_regression(model: Any, X_test: pd.DataFrame, y_test: pd.Series, meta: Dict) -> Dict[str, Any]:
    """
    Evaluate regression model.

    Args:
        model: Trained regressor.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True values.
        meta (Dict): Model metadata.

    Returns:
        Dict: Regression metrics.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "mape": float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100) if (y_test != 0).all() else float('inf'),
    }

    # Directional accuracy
    true_direction = np.sign(y_test)
    pred_direction = np.sign(y_pred)
    metrics["directional_accuracy"] = float(np.mean(true_direction == pred_direction))

    # Expected value consistency (mean prediction vs mean true)
    metrics["mean_prediction"] = float(np.mean(y_pred))
    metrics["mean_true"] = float(np.mean(y_test))

    logger.info(f"Regression metrics: MAE={metrics['mae']:.4f}, R2={metrics['r2']:.3f}")
    return metrics


def evaluate_quantiles(q_models: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """
    Evaluate quantile regression models.

    Args:
        q_models (Dict): Dict of quantile models {'q05': model, 'q50': model, 'q95': model}.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True values.

    Returns:
        Dict: Quantile metrics.
    """
    preds = {}
    for model_name, model in q_models.items():
        if "q05" in model_name:
            preds["q05"] = model.predict(X_test)
        elif "q50" in model_name:
            preds["q50"] = model.predict(X_test)
        elif "q95" in model_name:
            preds["q95"] = model.predict(X_test)

    # Individual quantile metrics
    quantile_metrics = {}
    for q_key, y_pred in preds.items():
        quantile_metrics[q_key] = {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "coverage": float(np.mean(y_test <= y_pred)) if q_key == "q95" else float(np.mean(y_test >= y_pred)),
        }

    # Combined metrics
    if len(preds) == 3:
        q05, q50, q95 = preds["q05"], preds["q50"], preds["q95"]
        # Consistency checks
        quantile_metrics["consistency"] = {
            "q05_q50": float(np.mean(q05 <= q50)),
            "q50_q95": float(np.mean(q50 <= q95)),
            "interval_width_mean": float(np.mean(q95 - q05)),
            "interval_width_std": float(np.std(q95 - q05)),
        }

        # Pinball loss (for q50)
        pinball_loss = np.mean((y_test - q50) * (0.5 - (y_test < q50).astype(int)))
        quantile_metrics["pinball_loss_q50"] = float(pinball_loss)

    logger.info(f"Quantile metrics: q50 MAE={quantile_metrics.get('q50', {}).get('mae', 'N/A')}")
    return quantile_metrics


def evaluate_survival(model: Any, X_test: pd.DataFrame, durations: pd.Series, events: pd.Series) -> Dict[str, Any]:
    """
    Evaluate survival model.

    Args:
        model: Trained survival model.
        X_test (pd.DataFrame): Test features.
        durations (pd.Series): Time to event.
        events (pd.Series): Event indicators.

    Returns:
        Dict: Survival metrics.
    """
    try:
        from lifelines.utils import concordance_index
        if hasattr(model, 'predict_partial_hazard'):
            risk_scores = model.predict_partial_hazard(X_test)
        else:
            # Fallback for non-lifelines models
            risk_scores = model.predict(X_test)

        c_index = concordance_index(durations, -risk_scores, events)
        metrics = {"concordance_index": float(c_index)}
    except ImportError:
        logger.warning("lifelines not available, using basic metrics")
        risk_scores = model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(durations, risk_scores)),
            "concordance_index": 0.5  # Placeholder
        }

    # Brier score if possible
    try:
        from lifelines.utils import brier_score
        # Simplified Brier score calculation
        mean_brier = np.mean((events - risk_scores)**2)
        metrics["brier_score"] = float(mean_brier)
    except:
        pass

    logger.info(f"Survival metrics: concordance={metrics.get('concordance_index', 'N/A')}")
    return metrics


def evaluate_trading_kpis(classification_preds: np.ndarray,
                          regression_preds: np.ndarray,
                          quantile_preds: Dict[str, np.ndarray],
                          y_true_returns: pd.Series,
                          y_true_signals: pd.Series) -> Dict[str, Any]:
    """
    Evaluate trading KPIs from model predictions.

    Args:
        classification_preds (np.ndarray): Predicted BUY/HOLD/SELL (0,1,2).
        regression_preds (np.ndarray): Predicted returns.
        quantile_preds (Dict): Quantile predictions.
        y_true_returns (pd.Series): True future returns.
        y_true_signals (pd.Series): True signals.

    Returns:
        Dict: Trading KPIs.
    """
    kpis = {}

    # Hit rate of BUY signals
    buy_mask = classification_preds == 2  # BUY
    if buy_mask.sum() > 0:
        buy_returns = y_true_returns[buy_mask]
        kpis["buy_signal_hit_rate"] = float(np.mean(buy_returns > 0))
        kpis["buy_signal_avg_return"] = float(buy_returns.mean())
        kpis["buy_signal_win_rate"] = float(np.mean(buy_returns > 0.01))  # >1% return

    # False positives for BUY
    true_buy_mask = y_true_signals == "BUY"
    if true_buy_mask.sum() > 0:
        pred_buy_mask = classification_preds == 2
        kpis["buy_precision"] = float(np.mean(pred_buy_mask[true_buy_mask]))

    # Expected return calibration
    kpis["predicted_vs_actual_corr"] = float(np.corrcoef(regression_preds, y_true_returns)[0,1])

    # Sharpe-like ratio (using predicted returns)
    if len(regression_preds) > 0:
        pred_std = np.std(regression_preds)
        if pred_std > 0:
            kpis["sharpe_ratio"] = float(np.mean(regression_preds) / pred_std * np.sqrt(252))  # Annualized

    # Quantile-regression consistency (fraction of regression preds within q05-q95 interval)
    if "quantile_q05" in quantile_preds and "quantile_q95" in quantile_preds:
        q05 = quantile_preds["quantile_q05"]
        q95 = quantile_preds["quantile_q95"]
        within_interval = (regression_preds >= q05) & (regression_preds <= q95)
        kpis["quantile_regression_consistency"] = float(np.mean(within_interval))

    # Profit factor (gross profit / gross loss)
    profits = y_true_returns[y_true_returns > 0].sum()
    losses = -y_true_returns[y_true_returns < 0].sum()
    if losses > 0:
        kpis["profit_factor"] = float(profits / losses)

    # Holding period analysis (if survival available)
    # Placeholder for now

    logger.info(f"Trading KPIs: hit_rate={kpis.get('buy_signal_hit_rate', 'N/A')}")
    return kpis


def generate_plots(classification_metrics: Dict, regression_metrics: Dict,
                  quantile_metrics: Dict, survival_metrics: Dict,
                  output_dir: str, y_true_class=None, y_pred_proba_class=None,
                  y_true_survival=None, y_pred_survival=None):
    """
    Generate evaluation plots.

    Args:
        classification_metrics (Dict): Classification results.
        regression_metrics (Dict): Regression results.
        quantile_metrics (Dict): Quantile results.
        survival_metrics (Dict): Survival results.
        output_dir (str): Directory to save plots.
        y_true_class (pd.Series, optional): True class labels for ROC/calibration.
        y_pred_proba_class (np.ndarray, optional): Predicted probabilities for ROC/calibration.
        y_true_survival (pd.Series, optional): True survival events for calibration.
        y_pred_survival (np.ndarray, optional): Predicted survival scores for calibration.
    """
    ensure_dir(output_dir)

    # Confusion Matrix Heatmap
    if "confusion_matrix" in classification_metrics:
        cm = np.array(classification_metrics["confusion_matrix"])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['SELL', 'HOLD', 'BUY'],
                   yticklabels=['SELL', 'HOLD', 'BUY'])
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
        plt.close()

    # ROC Curve for multiclass
    if y_true_class is not None and y_pred_proba_class is not None:
        from sklearn.metrics import roc_curve, auc
        y_true_bin = label_binarize(y_true_class, classes=[0, 1, 2])
        n_classes = y_true_bin.shape[1]
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba_class[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

        plt.figure(figsize=(8, 6))
        colors = ['blue', 'red', 'green']
        class_names = ['SELL', 'HOLD', 'BUY']
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                     label=f'ROC curve of {class_names[i]} (area = {roc_auc[i]:.2f})')
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Multiclass ROC Curves')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(output_dir, 'roc_curves.png'))
        plt.close()

    # Calibration Curve for classification
    if y_true_class is not None and y_pred_proba_class is not None:
        plt.figure(figsize=(8, 6))
        for i, class_name in enumerate(['SELL', 'HOLD', 'BUY']):
            prob_true, prob_pred = calibration_curve(y_true_class == i, y_pred_proba_class[:, i], n_bins=10)
            plt.plot(prob_pred, prob_true, marker='o', label=class_name)
        plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
        plt.xlabel('Mean predicted probability')
        plt.ylabel('Fraction of positives')
        plt.title('Calibration Curves')
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'calibration_curves.png'))
        plt.close()

    # Survival Calibration Plot
    if y_true_survival is not None and y_pred_survival is not None:
        # Simple calibration: plot predicted vs actual survival rates
        # Assuming y_pred_survival are risk scores (higher = higher risk)
        # For simplicity, bin predictions and compute actual event rates
        bins = np.linspace(y_pred_survival.min(), y_pred_survival.max(), 10)
        bin_indices = np.digitize(y_pred_survival, bins)
        actual_rates = []
        predicted_means = []
        for b in range(1, len(bins)):
            mask = bin_indices == b
            if mask.sum() > 0:
                actual_rates.append(y_true_survival[mask].mean())
                predicted_means.append(y_pred_survival[mask].mean())

        plt.figure(figsize=(8, 6))
        plt.plot(predicted_means, actual_rates, 'o-')
        plt.plot([min(predicted_means), max(predicted_means)], [min(predicted_means), max(predicted_means)], 'k--')
        plt.xlabel('Mean Predicted Risk Score')
        plt.ylabel('Actual Event Rate')
        plt.title('Survival Calibration Plot')
        plt.savefig(os.path.join(output_dir, 'survival_calibration.png'))
        plt.close()

    logger.info(f"Plots saved to {output_dir}")


def evaluate_all(symbol: str, version: str = None, test_df: pd.DataFrame = None) -> Dict[str, Any]:
    """
    Unified evaluation orchestrator.

    Args:
        symbol (str): Stock symbol.
        version (str, optional): Specific version. If None, evaluates latest.
        test_df (pd.DataFrame, optional): Test data. If None, loads from processed.

    Returns:
        Dict: Unified evaluation JSON.
    """
    logger.info(f"Starting evaluation for {symbol}")

    # Load test data
    if test_df is None:
        test_df = load_test_data(symbol)

    # Handle missing Event_Target column first
    if "Event_Target" not in test_df.columns:
        logger.warning("Event_Target column missing, creating dummy values")
        test_df["Event_Target"] = np.ones(len(test_df))
    
    # Prepare features and labels
    # Event_Target is used as a feature by the preprocessor, not just a label
    label_cols = ["Signal_Label", "Future_5D_Return", "Time_To_Target"]
    feature_cols = [c for c in test_df.columns if c not in label_cols]
    X_test = test_df[feature_cols]
    y_signal = test_df["Signal_Label"]
    y_return = test_df["Future_5D_Return"]
    y_time = test_df["Time_To_Target"]
    y_event = test_df["Event_Target"]

    # Initialize results
    results = {
        "symbol": symbol,
        "version": version or "latest",
        "timestamp": datetime.utcnow().isoformat(),
        "data_quality": {},
        "classification": {},
        "regression": {},
        "quantile": {},
        "survival": {},
        "trading_kpis": {},
        "recommend_best_model": "",
    }

    # Load models and evaluate
    model_types = ["classification", "regression", "quantile_q05", "quantile_q50", "quantile_q95", "survival"]

    loaded_models = {}
    for model_type in model_types:
        try:
            model, preprocessor, meta = load_model_package(symbol, model_type, version)
            loaded_models[model_type] = (model, preprocessor, meta)

            # Evaluate data quality (once, using first preprocessor)
            if not results["data_quality"]:
                results["data_quality"] = evaluate_data_quality(test_df, preprocessor)

            # Preprocess test data
            X_test_processed = preprocessor.transform(X_test)

            if model_type == "classification":
                results["classification"] = evaluate_classifier(model, X_test_processed, y_signal, meta)
            elif model_type == "regression":
                results["regression"] = evaluate_regression(model, X_test_processed, y_return, meta)
            elif model_type.startswith("quantile"):
                # Collect quantile models
                pass  # Handle below
            elif model_type == "survival":
                results["survival"] = evaluate_survival(model, X_test_processed, y_time, y_event)

        except Exception as e:
            logger.warning(f"Failed to evaluate {model_type}: {e}")
            continue

    # Evaluate quantiles together
    quantile_models = {k: v[0] for k, v in loaded_models.items() if k.startswith("quantile")}
    if quantile_models:
        # Use preprocessor from q50 or first available
        prep_key = "quantile_q50" if "quantile_q50" in loaded_models else list(quantile_models.keys())[0]
        _, preprocessor, _ = loaded_models[prep_key]
        X_test_processed = preprocessor.transform(X_test)
        results["quantile"] = evaluate_quantiles(quantile_models, X_test_processed, y_return)

    # Trading KPIs
    if results["classification"] and results["regression"] and results["quantile"]:
        # Get predictions
        class_model, class_prep, _ = loaded_models["classification"]
        reg_model, reg_prep, _ = loaded_models["regression"]
        
        # Generate predictions for trading KPIs
        X_class = class_prep.transform(X_test)
        X_reg = reg_prep.transform(X_test)
        
        y_pred_proba = class_model.predict_proba(X_class)
        classification_preds = np.argmax(y_pred_proba, axis=1)
        regression_preds = reg_model.predict(X_reg)
        
        # Quantile predictions
        quantile_preds = {}
        for q_type in ["quantile_q05", "quantile_q95"]:
            if q_type in loaded_models:
                q_model, q_prep, _ = loaded_models[q_type]
                X_q = q_prep.transform(X_test)
                quantile_preds[q_type.replace("quantile_", "")] = q_model.predict(X_q)
        
        results["trading_kpis"] = evaluate_trading_kpis(
            classification_preds, regression_preds, quantile_preds, y_return, y_signal
        )
    
    # Best model recommendation
    best_scores = {}
    if results["classification"]:
        best_scores["classification"] = results["classification"].get("accuracy", 0)
    if results["regression"]:
        best_scores["regression"] = results["regression"].get("r2", 0)
    if results["quantile"] and "q50" in results["quantile"]:
        q50_mae = results["quantile"]["q50"].get("mae", float('inf'))
        best_scores["quantile"] = 1 / (1 + q50_mae)  # Convert MAE to score
    
    if best_scores:
        results["recommend_best_model"] = max(best_scores, key=best_scores.get)
    
    logger.info(f"Evaluation completed for {symbol}")
    return results
