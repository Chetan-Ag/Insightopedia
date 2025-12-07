"""Test if models produce different predictions for different stocks"""
from src.models.model_registry import load_model, get_latest_version
from src.models.preprocessor import Preprocessor
from src.data.fetcher import fetch_stock
from src.features.feature_builder import build_features
import numpy as np
import os
from configs.settings import DATA_DIR

def test_model_predictions(symbol):
    """Test raw model predictions"""
    print(f"\n{'='*60}")
    print(f"Testing {symbol}")
    print(f"{'='*60}")
    
    # Load model
    version = get_latest_version(symbol, "classification")
    model, meta = load_model(symbol, "classification", version)
    print(f"Model version: {meta['version']}")
    print(f"Feature columns: {len(meta['feature_columns'])}")
    
    # Get data
    raw_df = fetch_stock(symbol)
    features_df = build_features(raw_df, symbol)
    
    # Load preprocessor
    preproc_path = os.path.join(DATA_DIR, meta['preprocessor_path'])
    if not os.path.exists(preproc_path):
        print(f"WARNING: Preprocessor not found at {preproc_path}")
        return
    
    preproc = Preprocessor.load(preproc_path)
    X_processed = preproc.transform(features_df.tail(1))
    
    # Get predictions
    proba = model.predict_proba(X_processed)
    pred_class = model.predict(X_processed)
    
    label_mapping = meta.get("label_mapping", {"SELL": 0, "HOLD": 1, "BUY": 2})
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    
    print(f"\nRaw Probabilities:")
    print(f"  SELL: {proba[0][0]:.4f}")
    print(f"  HOLD: {proba[0][1]:.4f}")
    print(f"  BUY:  {proba[0][2]:.4f}")
    print(f"\nPredicted Class: {reverse_mapping[pred_class[0]]}")
    print(f"Confidence: {np.max(proba[0]):.4f}")
    
    return {
        'symbol': symbol,
        'proba': proba[0],
        'class': reverse_mapping[pred_class[0]],
        'confidence': float(np.max(proba[0]))
    }

if __name__ == "__main__":
    stocks = ['AAPL', 'GOOGL', 'TCS.NS', 'AMD', 'NVDA', 'TSLA']
    results = []
    
    for stock in stocks:
        try:
            result = test_model_predictions(stock)
            results.append(result)
        except Exception as e:
            print(f"ERROR for {stock}: {e}")
    
    print(f"\n\n{'='*60}")
    print("SUMMARY - MODEL DIVERSITY CHECK")
    print(f"{'='*60}")
    print(f"{'Stock':<10} {'SELL':<10} {'HOLD':<10} {'BUY':<10} {'Signal':<6} {'Conf':<6}")
    print(f"{'-'*60}")
    for r in results:
        print(f"{r['symbol']:<10} {r['proba'][0]:<10.4f} {r['proba'][1]:<10.4f} {r['proba'][2]:<10.4f} {r['class']:<6} {r['confidence']:<6.3f}")
    
    # Check if all predictions are identical
    if len(results) > 1:
        first_class = results[0]['class']
        all_same = all(r['class'] == first_class for r in results)
        print(f"\n{'='*60}")
        if all_same:
            print("⚠️  WARNING: All stocks have SAME signal!")
        else:
            print("✅ SUCCESS: Models produce DIFFERENT signals!")
        print(f"{'='*60}")
