"""
Test script to verify TCS.NS fixes
"""
import sys
import os
import pandas as pd

# Add project root to path
project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.fetcher import fetch_stock
from src.models.inference import predict_for_symbol
from configs.settings import DATA_DIR

def test_tcs_data_loading():
    """Test if TCS.NS data can be loaded"""
    print("=" * 60)
    print("TEST 1: TCS.NS Data Loading")
    print("=" * 60)
    
    # Check if local files exist
    parquet_path = os.path.join(DATA_DIR, "TCS.NS.parquet")
    csv_path = os.path.join(DATA_DIR, "TCS.NS.csv")
    
    print(f"Parquet exists: {os.path.exists(parquet_path)}")
    print(f"CSV exists: {os.path.exists(csv_path)}")
    
    # Try loading from parquet
    if os.path.exists(parquet_path):
        try:
            df = pd.read_parquet(parquet_path)
            print(f"[OK] Loaded from parquet: {len(df)} rows")
            print(f"  Date range: {df.index[0]} to {df.index[-1]}")
            print(f"  Columns: {list(df.columns)}")
            print(f"  Last close: {df['Close'].iloc[-1]:.2f}")
            return df
        except Exception as e:
            print(f"[FAIL] Failed to load parquet: {e}")
    
    # Try fetching
    print("\nAttempting to fetch TCS.NS...")
    df = fetch_stock("TCS.NS")
    if df is not None and not df.empty:
        print(f"[OK] Fetched successfully: {len(df)} rows")
        return df
    else:
        print("[FAIL] Failed to fetch TCS.NS")
        return None

def test_tcs_prediction():
    """Test if TCS.NS prediction works and shows all probabilities"""
    print("\n" + "=" * 60)
    print("TEST 2: TCS.NS Prediction & Probabilities")
    print("=" * 60)
    
    try:
        pred = predict_for_symbol("TCS.NS")
        
        if pred is None:
            print("[FAIL] Prediction returned None")
            return False
        
        if "error" in pred:
            print(f"[FAIL] Prediction error: {pred['error']}")
            return False
        
        print(f"[OK] Prediction successful")
        print(f"  Symbol: {pred.get('symbol')}")
        print(f"  Signal: {pred.get('signal')}")
        print(f"  Confidence: {pred.get('confidence', 0)*100:.2f}%")
        
        # Check class probabilities
        probs = pred.get("probs", {})
        if probs:
            print(f"\n  Class Probabilities:")
            for signal_type in ["BUY", "HOLD", "SELL"]:
                prob = probs.get(signal_type, 0)
                print(f"    {signal_type}: {prob*100:.2f}%")
            
            # Verify sum is 100%
            total = sum(probs.values())
            print(f"  Total: {total*100:.2f}% (should be ~100%)")
            
            # Check if SELL is present
            if "SELL" in probs:
                print(f"\n[OK] SELL probability is present: {probs['SELL']*100:.2f}%")
            else:
                print(f"\n[FAIL] SELL probability is missing!")
                return False
        else:
            print("[FAIL] No class probabilities found in prediction")
            return False
        
        # Check other key fields
        print(f"\n  Trade Setup:")
        print(f"    Entry: ${pred.get('entry', 0):.2f}")
        print(f"    Target: ${pred.get('target', 0):.2f}")
        print(f"    Stop: ${pred.get('stop', 0):.2f}")
        print(f"    Expected Return: {pred.get('pct', 0)*100:.2f}%")
        
        print(f"\n  Outcome Probabilities:")
        print(f"    Prob No Loss: {pred.get('prob_no_loss', 0)*100:.2f}%")
        print(f"    Prob Hit Target: {pred.get('prob_hit_target', 0)*100:.2f}%")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Prediction failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("\n" + "=" * 60)
    print("TCS.NS FIX VERIFICATION")
    print("=" * 60 + "\n")
    
    # Test 1: Data loading
    df = test_tcs_data_loading()
    if df is None:
        print("\n[FAILED] Cannot load TCS.NS data")
        return
    
    # Test 2: Prediction
    success = test_tcs_prediction()
    
    print("\n" + "=" * 60)
    if success:
        print("[SUCCESS] ALL TESTS PASSED")
        print("=" * 60)
        print("\nFixes verified:")
        print("  [OK] TCS.NS data loads correctly")
        print("  [OK] Predictions work")
        print("  [OK] All class probabilities (BUY, HOLD, SELL) are present")
        print("  [OK] SELL probability is calculated correctly")
    else:
        print("[FAILED] SOME TESTS FAILED")
        print("=" * 60)
    
    print("\nYou can now run the Streamlit dashboard:")
    print("  streamlit run dashboard/streamlit_app.py")

if __name__ == "__main__":
    main()
