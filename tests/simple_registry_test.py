import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import os

def test_registry_load():
    symbol = "AAPL"
    
    print("=== Registry Load Test ===")
    
    # Load classification model
    model, meta = load_model(symbol, "classification")
    print(f"Loaded model: {meta['model_type']} {meta['version']}")
    
    # Load preprocessor
    pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
    print("Preprocessor loaded successfully")
    
    # Create fake test row with correct columns
    cols = meta["feature_columns"]
    X_sample = pd.DataFrame([[0]*len(cols)], columns=cols)
    print(f"Created test sample with {len(cols)} features")
    
    # Transform sample
    X_prep = pre.transform(X_sample)
    print(f"Transformed sample shape: {X_prep.shape}")
    
    # Predict
    pred = model.predict(X_prep)
    proba = model.predict_proba(X_prep)
    
    print(f"Prediction: {pred}")
    print(f"Probabilities: {proba}")
    
    print("=== Registry Load Test PASSED ===")
    return True

if __name__ == "__main__":
    test_registry_load()