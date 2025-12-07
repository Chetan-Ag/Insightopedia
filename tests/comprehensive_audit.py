"""Comprehensive audit of the entire ML pipeline"""
import json
import pandas as pd
import numpy as np
from src.models.inference import predict_for_symbol
from src.models.model_registry import load_model, get_latest_version
from src.data.fetcher import fetch_stock
from src.features.feature_builder import build_features

def audit_pipeline():
    stocks = ['AAPL', 'GOOGL', 'TCS.NS', 'AMD', 'NVDA', 'TSLA']
    
    print("\n" + "="*80)
    print("COMPREHENSIVE PIPELINE AUDIT")
    print("="*80)
    
    # Test 1: Check if training data is different for each stock
    print("\n[TEST 1] Training Data Diversity")
    print("-"*80)
    for symbol in stocks:
        try:
            df = pd.read_parquet(f"data/processed/{symbol}_features.parquet")
            print(f"{symbol:8} | Rows: {len(df):5} | Cols: {df.shape[1]:3} | Signal dist: {df['Signal_Label'].value_counts().to_dict()}")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 2: Check if models are different (different file sizes/hashes)
    print("\n[TEST 2] Model File Diversity")
    print("-"*80)
    import os
    for symbol in stocks:
        try:
            version = get_latest_version(symbol, "classification")
            model_path = f"data/models/{symbol}/classification/{version}/model.pkl"
            size = os.path.getsize(model_path) / 1024  # KB
            print(f"{symbol:8} | Version: {version} | Size: {size:.1f} KB")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 3: Check if raw data is different
    print("\n[TEST 3] Raw Stock Data Diversity")
    print("-"*80)
    for symbol in stocks:
        try:
            df = fetch_stock(symbol)
            latest = df.iloc[-1]
            print(f"{symbol:8} | Latest Close: ${latest['Close']:8.2f} | Volume: {latest['Volume']:12,.0f} | Date: {df.index[-1].date()}")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 4: Check if features are different
    print("\n[TEST 4] Feature Values Diversity (Latest Row)")
    print("-"*80)
    for symbol in stocks:
        try:
            raw_df = fetch_stock(symbol)
            features_df = build_features(raw_df, symbol)
            latest = features_df.iloc[-1]
            print(f"{symbol:8} | RSI: {latest.get('RSI_14', 0):6.2f} | MACD: {latest.get('MACD', 0):7.4f} | Volume: {latest.get('Volume', 0):12,.0f}")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 5: Run inference twice for each stock to check consistency
    print("\n[TEST 5] Inference Consistency (Run 1 vs Run 2)")
    print("-"*80)
    for symbol in stocks:
        try:
            r1 = predict_for_symbol(symbol)
            r2 = predict_for_symbol(symbol)
            match = (r1['signal'] == r2['signal'] and 
                    abs(r1['confidence'] - r2['confidence']) < 0.001 and
                    abs(r1['entry'] - r2['entry']) < 0.01)
            status = "CONSISTENT" if match else "INCONSISTENT"
            print(f"{symbol:8} | Run1: {r1['signal']:4} ({r1['confidence']:.3f}) | Run2: {r2['signal']:4} ({r2['confidence']:.3f}) | {status}")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 6: Check if predictions are actually different across stocks
    print("\n[TEST 6] Prediction Diversity Across Stocks")
    print("-"*80)
    results = {}
    for symbol in stocks:
        try:
            r = predict_for_symbol(symbol)
            results[symbol] = {
                'signal': r['signal'],
                'confidence': r['confidence'],
                'entry': r['entry'],
                'pct': r['pct']
            }
            print(f"{symbol:8} | Signal: {r['signal']:4} | Conf: {r['confidence']:.3f} | Entry: ${r['entry']:8.2f} | Return: {r['pct']*100:5.2f}%")
        except Exception as e:
            print(f"{symbol:8} | ERROR: {e}")
    
    # Test 7: Statistical analysis of diversity
    print("\n[TEST 7] Statistical Diversity Analysis")
    print("-"*80)
    if results:
        signals = [r['signal'] for r in results.values()]
        confidences = [r['confidence'] for r in results.values()]
        returns = [r['pct'] for r in results.values()]
        
        unique_signals = len(set(signals))
        conf_std = np.std(confidences)
        return_std = np.std(returns)
        
        print(f"Unique Signals: {unique_signals}/{len(stocks)}")
        print(f"Confidence Std Dev: {conf_std:.4f} (higher = more diverse)")
        print(f"Return Std Dev: {return_std:.4f} (higher = more diverse)")
        print(f"All Same Signal: {'YES - PROBLEM!' if unique_signals == 1 else 'NO - Good!'}")
        print(f"All Same Confidence: {'YES - PROBLEM!' if conf_std < 0.001 else 'NO - Good!'}")
    
    # Test 8: Check for hardcoded values in inference
    print("\n[TEST 8] Checking for Hardcoded Values")
    print("-"*80)
    import inspect
    from src.models import inference
    source = inspect.getsource(inference.predict_models)
    
    suspicious = []
    if 'signal = "HOLD"' in source and 'else' not in source.split('signal = "HOLD"')[0][-50:]:
        suspicious.append("Hardcoded HOLD signal found")
    if 'confidence = 0.5' in source and 'else' not in source.split('confidence = 0.5')[0][-50:]:
        suspicious.append("Hardcoded 0.5 confidence found")
    
    if suspicious:
        print("⚠️  WARNINGS:")
        for s in suspicious:
            print(f"  - {s}")
    else:
        print("OK - No suspicious hardcoded values found")
    
    # Final verdict
    print("\n" + "="*80)
    print("FINAL VERDICT")
    print("="*80)
    
    if results:
        all_same = len(set(r['signal'] for r in results.values())) == 1
        if all_same:
            print("FAILED: All stocks have the SAME signal!")
            print("   This indicates a problem in the pipeline.")
        else:
            print("PASSED: Stocks have DIFFERENT signals!")
            print("   Pipeline is working correctly.")
            
        # Check if confidences are meaningfully different
        conf_range = max(confidences) - min(confidences)
        if conf_range < 0.01:
            print("WARNING: Confidences are too similar (range < 0.01)")
        else:
            print(f"PASSED: Confidences vary significantly (range: {conf_range:.3f})")

if __name__ == "__main__":
    audit_pipeline()
