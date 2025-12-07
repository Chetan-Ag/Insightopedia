"""Run complete pipeline: fetch -> features -> labels -> train -> inference"""
import sys
import json
from src.data.fetcher import fetch_stock
from src.data.validator import validate_price_data
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels
from src.models.trainer import train_all_models
from src.models.inference import predict_for_symbol

def run_pipeline(symbol):
    print(f"\n{'='*60}")
    print(f"Running pipeline for {symbol}")
    print(f"{'='*60}\n")
    
    # Fetch and build features
    print(f"[1/4] Fetching data for {symbol}...")
    df = fetch_stock(symbol)
    validate_price_data(df)
    
    print(f"[2/4] Building features for {symbol}...")
    features = build_features(df, symbol)
    
    print(f"[3/4] Building labels for {symbol}...")
    labeled_data = build_labels(features)
    print(f"Labeled data shape: {labeled_data.shape}")
    
    # Save labeled data for training
    import os
    from configs.settings import DATA_DIR
    output_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
    labeled_data.to_parquet(output_path)
    print(f"Saved labeled data to {output_path}")
    
    print(f"[4/4] Training models for {symbol}...")
    train_all_models(symbol)
    
    print(f"\n[5/5] Running inference for {symbol}...")
    result = predict_for_symbol(symbol)
    
    print(f"\n{'='*60}")
    print(f"RESULTS FOR {symbol}")
    print(f"{'='*60}")
    print(json.dumps(result, indent=2))
    
    return result

if __name__ == "__main__":
    symbols = sys.argv[1:] if len(sys.argv) > 1 else ["AMD", "NVDA", "TSLA"]
    
    results = {}
    for symbol in symbols:
        try:
            results[symbol] = run_pipeline(symbol)
        except Exception as e:
            print(f"ERROR for {symbol}: {e}")
            results[symbol] = {"error": str(e)}
    
    print(f"\n\n{'='*60}")
    print("SUMMARY OF ALL PREDICTIONS")
    print(f"{'='*60}\n")
    
    for symbol, result in results.items():
        if "error" in result:
            print(f"{symbol}: ERROR - {result['error']}")
        else:
            signal = result.get("prediction", {}).get("signal", "N/A")
            confidence = result.get("prediction", {}).get("confidence", 0)
            print(f"{symbol}: {signal} (confidence: {confidence:.2f})")
