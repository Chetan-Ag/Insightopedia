import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import os

def test_quantiles():
    symbol = "AAPL"
    
    print("=== Testing Quantile Models ===")
    
    # Load preprocessor
    _, meta = load_model(symbol, "classification")
    pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
    
    # Create test sample
    cols = meta["feature_columns"]
    X_sample = pd.DataFrame([[0]*len(cols)], columns=cols)
    
    # Test quantile models
    predictions = {}
    for q in ["quantile_q05", "quantile_q50", "quantile_q95"]:
        m, meta_q = load_model("AAPL", q)
        X_q = pre.transform(X_sample)
        pred = m.predict(X_q)[0]
        predictions[q] = pred
        print(f"{q}: {pred:.6f}")
    
    # Check ordering
    q05 = predictions["quantile_q05"]
    q50 = predictions["quantile_q50"] 
    q95 = predictions["quantile_q95"]
    
    print(f"\nOrdering: {q05:.6f} <= {q50:.6f} <= {q95:.6f}")
    
    if q05 <= q50 <= q95:
        print("PASSED: Correct quantile ordering")
        return True
    else:
        print("FAILED: Incorrect quantile ordering")
        return False

if __name__ == "__main__":
    test_quantiles()