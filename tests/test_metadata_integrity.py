import sys
sys.path.insert(0, '.')
from src.models.model_registry import load_model
import json
import os

def test_metadata_integrity():
    symbol = "AAPL"
    model_types = ["classification", "regression", "quantile_q05", "quantile_q50", "quantile_q95", "survival"]
    
    print("=== Comprehensive Metadata Integrity Test ===")
    
    required_fields = [
        "symbol", "version", "model_type", "trained_at", "metrics",
        "hyperparameters", "feature_columns", "feature_hash",
        "preprocessor_path", "pipeline", "model_size_mb",
        "model_hash", "schema_version"
    ]
    
    for model_type in model_types:
        print(f"\nTesting {model_type} metadata...")
        
        try:
            # Load model to get metadata
            model, meta = load_model(symbol, model_type)
            
            # Check metadata from registry
            print(f"  Registry metadata: {len(meta)} fields")
            
            # Check metadata file on disk
            folder = f"data/models/{symbol}/{model_type}/{meta['version']}/"
            metadata_file = folder + "metadata.json"
            
            if os.path.exists(metadata_file):
                with open(metadata_file) as f:
                    disk_metadata = json.load(f)
                
                print(f"  Disk metadata: {len(disk_metadata)} fields")
                
                # Validate required fields
                missing_fields = []
                for field in required_fields:
                    if field not in disk_metadata:
                        missing_fields.append(field)
                
                if missing_fields:
                    print(f"  FAILED: Missing fields: {missing_fields}")
                    return False
                else:
                    print(f"  PASSED: All required fields present")
                
                # Validate field types and content
                validations = [
                    (disk_metadata["symbol"] == symbol, "Symbol matches"),
                    (disk_metadata["model_type"] == model_type, "Model type matches"),
                    (isinstance(disk_metadata["metrics"], dict), "Metrics is dict"),
                    (isinstance(disk_metadata["feature_columns"], list), "Feature columns is list"),
                    (len(disk_metadata["feature_columns"]) > 0, "Has feature columns"),
                    (disk_metadata["schema_version"] == 1, "Schema version is 1"),
                    (disk_metadata["model_size_mb"] > 0, "Model size > 0")
                ]
                
                for validation, description in validations:
                    if validation:
                        print(f"    ✓ {description}")
                    else:
                        print(f"    ✗ {description}")
                        return False
            else:
                print(f"  FAILED: Metadata file not found: {metadata_file}")
                return False
                
        except Exception as e:
            print(f"  FAILED: Error testing {model_type}: {e}")
            return False
    
    print("\n=== All Metadata Integrity Tests PASSED ===")
    return True

if __name__ == "__main__":
    test_metadata_integrity()