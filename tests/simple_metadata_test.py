import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
import json
import os

def test_metadata():
    print("=== Metadata Integrity Test ===")
    
    # Load classification model
    model, meta = load_model("AAPL", "classification")
    print(f"Loaded model: {meta['model_type']} {meta['version']}")
    
    # Check metadata file
    folder = f"data/models/AAPL/classification/{meta['version']}/"
    with open(folder + "metadata.json") as f:
        metadata = json.load(f)
    
    required_fields = [
        "symbol","version","model_type","trained_at","metrics",
        "hyperparameters","feature_columns","feature_hash",
        "preprocessor_path","pipeline","model_size_mb",
        "model_hash","schema_version"
    ]
    
    print(f"Checking {len(required_fields)} required fields...")
    
    missing_fields = []
    for field in required_fields:
        if field not in metadata:
            missing_fields.append(field)
    
    if missing_fields:
        print(f"FAILED: Missing fields: {missing_fields}")
        return False
    else:
        print("Metadata integrity: PASSED")
        print(f"All {len(required_fields)} required fields present")
        return True

if __name__ == "__main__":
    test_metadata()