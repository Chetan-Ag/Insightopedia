from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor
import pandas as pd
import os

symbol = "AAPL"

# Load classification
model, meta = load_model(symbol, "classification")

print("Loaded model:", meta["model_type"], meta["version"])

# Load preprocessor
pre = Preprocessor.load(os.path.join(DATA_DIR, meta["preprocessor_path"]))

# Create fake test row with correct columns
cols = meta["feature_columns"]
X_sample = pd.DataFrame([[0]*len(cols)], columns=cols)

# Transform sample
X_prep = pre.transform(X_sample)

# Predict
pred = model.predict(X_prep)
proba = model.predict_proba(X_prep)

print("Prediction:", pred)
print("Proba:", proba)

# Test quantile models
print("\n=== Testing Quantile Models ===")
for q in ["quantile_q05", "quantile_q50", "quantile_q95"]:
    m, meta_q = load_model("AAPL", q)
    X_q = pre.transform(X_sample)
    pred = m.predict(X_q)
    print(q, pred)

# Test survival model
print("\n=== Testing Survival Model ===")
surv_model, surv_meta = load_model("AAPL", "survival")
X_s = pre.transform(X_sample)

try:
    pred_surv = surv_model.predict_partial_hazard(X_s)
    print("Survival hazard:", pred_surv)
except:
    pred_surv = surv_model.predict(X_s)
    print("Fallback survival prediction:", pred_surv)

# Test metadata integrity
print("\n=== Testing Metadata Integrity ===")
import json
import os

folder = f"data/models/AAPL/classification/{meta['version']}/"
with open(folder + "metadata.json") as f:
    metadata = json.load(f)

required_fields = [
    "symbol","version","model_type","trained_at","metrics",
    "hyperparameters","feature_columns","feature_hash",
    "preprocessor_path","pipeline","model_size_mb",
    "model_hash","schema_version"
]

for field in required_fields:
    assert field in metadata, f"Missing field: {field}"

print("Metadata integrity: PASSED")

# Test preprocessor integrity hash
print("\n=== Testing Preprocessor Integrity Hash ===")
feature_hash_saved = metadata["feature_hash"]
feature_hash_current = pre._feature_hash

print("Saved:", feature_hash_saved)
print("Current:", feature_hash_current)

if feature_hash_saved == feature_hash_current:
    print("Preprocessor consistency: PASSED")
else:
    print("Preprocessor consistency: FAILED - Hash mismatch")