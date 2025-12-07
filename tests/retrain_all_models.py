import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.scripts.train import train_all_models

if __name__ == "__main__":
    symbols = ["AAPL", "AMD", "GOOGL", "INTC", "NVDA", "PYPL", "SNAP", "TCS.NS", "TSLA", "ZM"]
    
    print("=" * 60)
    print("RETRAINING ALL MODELS WITH CORRECTED LABELS")
    print("=" * 60)
    
    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"Training: {symbol}")
        print(f"{'='*60}")
        try:
            train_all_models(symbol)
            print(f"✓ {symbol} completed")
        except Exception as e:
            print(f"✗ {symbol} failed: {e}")
    
    print("\n" + "=" * 60)
    print("RETRAINING COMPLETE")
    print("=" * 60)
