#!/usr/bin/env python3
"""
Pipeline:
1. Fetch data
2. Validate data
3. Build features
4. Build labels
5. Train/test split
6. Preprocessing
7. Train all models (classification, regression, quantiles, survival)
8. Evaluate models
9. Save model metadata
10. Print training summary
"""

import argparse
import logging
import os
import pandas as pd
from datetime import datetime

# Pipeline components
from src.data.fetcher import fetch_stock
from src.data.validator import validate_price_data
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels
from src.models.preprocessor import Preprocessor
from src.models.trainer import train_all_models
from src.models.evaluate import evaluate_all

# Utils
from src.utils.logger import get_logger
from configs.settings import DATA_DIR

# Setup logging
logger = get_logger("train", logfile="train.log")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train ML models for trading platform")
    parser.add_argument("--symbol", required=True, help="Stock symbol (e.g., AAPL)")
    parser.add_argument("--period", default="5y", help="Data period (default: 5y)")
    parser.add_argument("--interval", default="1d", help="Data interval (default: 1d)")

    args = parser.parse_args()
    symbol = args.symbol.upper()

    logger.info(f"Starting training pipeline for {symbol}")
    start_time = datetime.now()

    try:
        # STEP 1: Fetch Data
        logger.info("STEP 1: Fetching data...")
        df = fetch_stock(symbol)
        if df is None or df.empty:
            raise ValueError(f"Failed to fetch data for {symbol}")
        logger.info(f"Fetched {len(df)} rows of data for {symbol}")

        # STEP 2: Validate Data
        logger.info("STEP 2: Validating data...")
        valid, msg = validate_price_data(df)
        if not valid:
            raise ValueError(f"Data validation failed: {msg}")
        logger.info("Data validation passed")

        # STEP 3: Build Features
        logger.info("STEP 3: Building features...")
        df_features = build_features(df, symbol=symbol, cache=False)
        logger.info(f"Built {len(df_features.columns)} features")

        # STEP 4: Build Labels
        logger.info("STEP 4: Building labels...")
        df_labels = build_labels(df_features)
        logger.info(f"Built labels, final shape: {df_labels.shape}")

        # STEP 5: Train/Test Split
        logger.info("STEP 5: Train/test split...")
        # Use last 20% as test set (out-of-sample)
        test_size = int(0.2 * len(df_labels))
        if test_size < 50:
            test_size = min(50, len(df_labels) // 2)

        train_df = df_labels.iloc[:-test_size]
        test_df = df_labels.iloc[-test_size:]

        logger.info(f"Train set: {len(train_df)} rows, Test set: {len(test_df)} rows")

        # STEP 6: Preprocessing
        logger.info("STEP 6: Preprocessing...")
        label_cols = [
            "Signal_Label", "Directional_Label", "Volatility_Adjusted_Signal",
            "Future_1D_Return", "Future_3D_Return", "Future_5D_Return",
            "Future_10D_Return", "Future_21D_Return",
            "Time_To_Target", "Event_Target", "ATR_Ratio", "Volatility_Adjusted_Return"
        ]
        feature_cols = [c for c in train_df.columns if c not in label_cols]
        
        pre = Preprocessor()
        X_train = pre.fit_transform(train_df[feature_cols])
        X_test = pre.transform(test_df[feature_cols])
        
        # Save preprocessor
        preprocessor_path = os.path.join(DATA_DIR, "models", symbol, "preprocessor.joblib")
        os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
        pre.save(preprocessor_path)
        logger.info(f"Saved preprocessor to {preprocessor_path}")
        
        # Save processed data for trainer
        processed_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df_labels.to_parquet(processed_path, index=True)
        logger.info(f"Saved processed data to {processed_path}")

        # STEP 7: Train All Models
        logger.info("STEP 7: Training all models...")
        trained_feature_cols = train_all_models(symbol, train_df, test_df, pre, feature_cols)
        logger.info("All models trained and saved")

        # STEP 8: Evaluate Models
        logger.info("STEP 8: Evaluating models...")
        eval_results = evaluate_all(symbol)
        logger.info("Model evaluation completed")

        # STEP 9: Save Model Metadata (handled in trainer)

        # STEP 10: Final Training Output
        end_time = datetime.now()
        duration = end_time - start_time

        print("\n" + "="*60)
        print(f"TRAINING COMPLETE FOR {symbol}")
        print("="*60)
        print(f"Duration: {duration}")
        print(f"Data rows: {len(df_labels)}")
        print(f"Features: {len(trained_feature_cols)}")
        print()

        # Print key metrics
        if "classification" in eval_results:
            cls = eval_results["classification"]
            print("CLASSIFICATION:")
            print(f"  Accuracy: {cls.get('accuracy', 0):.3f}")
            print(f"  F1 Score: {cls.get('f1', 0):.3f}")
            print()

        if "regression" in eval_results:
            reg = eval_results["regression"]
            print("REGRESSION:")
            print(f"  MAE: {reg.get('mae', 0):.4f}")
            print(f"  R2: {reg.get('r2', 0):.3f}")
            print()

        if "quantile" in eval_results:
            quant = eval_results["quantile"]
            print("QUANTILE:")
            for q in ["q05", "q50", "q95"]:
                if q in quant:
                    print(f"  {q.upper()}: MAE={quant[q].get('mae', 0):.4f}")
            print()

        if "survival" in eval_results:
            surv = eval_results["survival"]
            if "concordance_index" in surv:
                print("SURVIVAL:")
                print(f"  Concordance Index: {surv['concordance_index']:.3f}")
                print()

        print(f"Models saved in: data/models/{symbol}/")
        print("="*60)
        
        # Save evaluation summary
        import json
        eval_summary_path = os.path.join(DATA_DIR, "models", symbol, "evaluation.json")
        with open(eval_summary_path, "w") as f:
            json.dump(eval_results, f, indent=2)
        logger.info(f"Saved evaluation summary to {eval_summary_path}")

        logger.info(f"Training pipeline completed successfully for {symbol}")

    except Exception as e:
        logger.error(f"Training failed for {symbol}: {e}")
        raise


if __name__ == "__main__":
    main()
