import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.data.fetcher import fetch_stock
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels
from src.models.trainer import train_all_models
from configs.settings import DATA_DIR

symbols = ["AAPL", "AMD", "GOOGL", "INTC", "NVDA", "PYPL", "SNAP", "TCS.NS", "TSLA", "ZM"]

print("=" * 60)
print("FIXING LABELS AND RETRAINING MODELS")
print("=" * 60)

for symbol in symbols:
    print(f"\n[{symbol}] Processing...")
    
    try:
        # 1. Fetch data
        df = fetch_stock(symbol)
        if df is None or df.empty:
            print(f"[{symbol}] SKIP - No data")
            continue
        
        # 2. Build features
        df = build_features(df, symbol=symbol)
        
        # 3. Build labels with CORRECTED logic
        df = build_labels(df)
        
        # 4. Save processed data
        output_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_parquet(output_path)
        print(f"[{symbol}] Labels regenerated: {len(df)} rows")
        
        # 5. Train models
        train_all_models(symbol)
        print(f"[{symbol}] COMPLETE")
        
    except Exception as e:
        print(f"[{symbol}] FAILED: {e}")

print("\n" + "=" * 60)
print("ALL DONE - Dashboard will now show correct signals")
print("=" * 60)
