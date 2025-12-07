import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import numpy as np
import os

def test_quantile_models():
    symbol = "AAPL"
    
    print("=== Quantile Models Test ===")
    
    # Load preprocessor (using classification model metadata)
    _, meta = load_model(symbol, "classification")
    pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
    
    # Create test samples with different values
    cols = meta["feature_columns"]
    test_samples = [
        [0.0] * len(cols),      # All zeros
        [0.1] * len(cols),      # Small positive
        [-0.1] * len(cols),     # Small negative
        [1.0] * len(cols),      # Large positive
    ]
    
    quantile_models = {}
    
    # Load all quantile models
    for q in ["quantile_q05", "quantile_q50", "quantile_q95"]:
        model, _ = load_model(symbol, q)
        quantile_models[q] = model
        print(f"Loaded {q}")
    
    print("\n=== Testing Quantile Ordering ===")
    
    for i, sample in enumerate(test_samples):
        X_sample = pd.DataFrame([sample], columns=cols)
        X_prep = pre.transform(X_sample)
        
        predictions = {}
        for q_name, model in quantile_models.items():
            pred = model.predict(X_prep)[0]
            predictions[q_name] = pred
        
        q05 = predictions["quantile_q05"]
        q50 = predictions["quantile_q50"] 
        q95 = predictions["quantile_q95"]
        
        print(f"Sample {i+1}: q05={q05:.6f}, q50={q50:.6f}, q95={q95:.6f}")
        
        # Verify ordering: q05 <= q50 <= q95
        if q05 <= q50 <= q95:
            print(f"  ✓ Correct ordering: {q05:.6f} <= {q50:.6f} <= {q95:.6f}")
        else:
            print(f"  ✗ INCORRECT ordering: {q05:.6f} <= {q50:.6f} <= {q95:.6f}")
            return False
    
    print("\n=== Quantile Models Test PASSED ===")
    return True

if __name__ == "__main__":
    test_quantile_models()