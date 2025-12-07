import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.models.inference import predict_for_symbol
from src.data.fetcher import fetch_stock
import json

# Test prediction
ticker = "AAPL"
print(f"Testing prediction for {ticker}...")

try:
    df = fetch_stock(ticker)
    print(f"Fetched {len(df)} rows of data")
    
    pred = predict_for_symbol(ticker, raw_df=df)
    print("\nPrediction result:")
    print(json.dumps(pred, indent=2, default=str))
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
