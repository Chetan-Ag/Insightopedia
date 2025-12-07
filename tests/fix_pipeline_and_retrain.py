import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.data.fetcher import fetch_stock
from src.labels.label_builder import build_labels
from src.features.indicators import compute_all_indicators
from src.features.feature_builder import _add_price_features
from src.models.trainer import train_all_models
from configs.settings import DATA_DIR

symbols = ["AAPL", "GOOGL", "NVDA"]

print("=" * 60)
print("FIXING PIPELINE ORDER AND RETRAINING")
print("=" * 60)

for symbol in symbols:
    print(f"\n[{symbol}] Processing...")
    
    try:
        # 1. Fetch raw data
        df = fetch_stock(symbol)
        if df is None or df.empty:
            print(f"[{symbol}] SKIP - No data")
            continue
        
        # 2. Add labels FIRST (before features)
        df = build_labels(df)
        print(f"[{symbol}] Labels added: {len(df)} rows")
        
        # Check label distribution
        label_dist = df['Signal_Label'].value_counts()
        print(f"[{symbol}] Label distribution: {label_dist.to_dict()}")
        
        # 3. Add indicators
        df = compute_all_indicators(df)
        
        # 4. Add price features
        df = _add_price_features(df)
        
        # 5. Drop NaN only from feature columns, keep labels intact
        feature_cols = [c for c in df.columns if 'Future' not in c and 'Label' not in c and 'Event' not in c and 'Time_To' not in c]
        df[feature_cols] = df[feature_cols].ffill().bfill().fillna(1e-8)
        
        # 6. Final cleanup - drop rows where labels are NaN
        df = df.dropna(subset=['Signal_Label', 'Future_5D_Return'])
        
        print(f"[{symbol}] After cleanup: {len(df)} rows")
        final_dist = df['Signal_Label'].value_counts()
        print(f"[{symbol}] Final distribution: {final_dist.to_dict()}")
        
        # 7. Save processed data
        output_path = os.path.join(DATA_DIR, "processed", f"{symbol}_features.parquet")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_parquet(output_path)
        
        # 8. Train models
        train_all_models(symbol)
        print(f"[{symbol}] COMPLETE")
        
    except Exception as e:
        print(f"[{symbol}] FAILED: {e}")

print("\n" + "=" * 60)
print("PIPELINE FIX COMPLETE")
print("=" * 60)
