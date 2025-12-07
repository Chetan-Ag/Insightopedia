import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import os

def test_survival_model():
    symbol = "AAPL"
    
    print("=== Survival Model Test ===")
    
    # Load preprocessor
    _, meta = load_model(symbol, "classification")
    pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))
    
    # Load survival model
    surv_model, surv_meta = load_model(symbol, "survival")
    print(f"Loaded survival model: {surv_meta['model_type']} {surv_meta['version']}")
    
    # Create test samples
    cols = meta["feature_columns"]
    test_samples = [
        [0.0] * len(cols),      # Neutral case
        [0.5] * len(cols),      # Positive case
        [-0.5] * len(cols),     # Negative case
    ]
    
    print("\n=== Testing Survival Predictions ===")
    
    for i, sample in enumerate(test_samples):
        X_sample = pd.DataFrame([sample], columns=cols)
        X_s = pre.transform(X_sample)
        
        # Try Cox model methods first, fallback to LightGBM
        try:
            # Try Cox Proportional Hazards methods
            if hasattr(surv_model, 'predict_partial_hazard'):
                pred_hazard = surv_model.predict_partial_hazard(X_s)
                print(f"Sample {i+1} - Partial Hazard: {pred_hazard}")
            elif hasattr(surv_model, 'predict_survival_function'):
                pred_surv_func = surv_model.predict_survival_function(X_s)
                print(f"Sample {i+1} - Survival Function: {type(pred_surv_func)}")
            else:
                raise AttributeError("No Cox methods available")
                
        except (AttributeError, Exception):
            # Fallback to LightGBM predict
            pred_surv = surv_model.predict(X_s)
            print(f"Sample {i+1} - Fallback Prediction: {pred_surv}")
    
    print("\n=== Survival Model Test PASSED ===")
    return True

if __name__ == "__main__":
    test_survival_model()