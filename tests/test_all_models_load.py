import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import os

def test_all_models():
    symbol = "AAPL"
    model_types = ["classification", "regression", "quantile_q05", "quantile_q50", "quantile_q95", "survival"]
    
    print(f"=== Testing All Model Types for {symbol} ===")
    
    for model_type in model_types:
        try:
            print(f"\n--- Testing {model_type} ---")
            
            # Load model
            model, meta = load_model(symbol, model_type)
            print(f"Loaded: {meta['model_type']} {meta['version']}")
            
            # Load preprocessor
            pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
            
            # Create test data
            cols = meta["feature_columns"]
            X_sample = pd.DataFrame([[0.1]*len(cols)], columns=cols)
            X_prep = pre.transform(X_sample)
            
            # Test prediction
            if model_type == "classification":
                pred = model.predict(X_prep)
                proba = model.predict_proba(X_prep)
                print(f"Prediction: {pred}")
                print(f"Probabilities: {proba}")
            else:
                pred = model.predict(X_prep)
                print(f"Prediction: {pred}")
                
            print(f"✅ {model_type} - SUCCESS")
            
        except Exception as e:
            print(f"❌ {model_type} - FAILED: {e}")
    
    print("\n=== Model Loading Test Complete ===")

if __name__ == "__main__":
    test_all_models()