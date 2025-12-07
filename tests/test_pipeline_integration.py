import unittest
import sys
import os
import json
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.model_registry import load_model
from configs.settings import DATA_DIR
from src.models.preprocessor import Preprocessor


class TestPipelineIntegration(unittest.TestCase):
    """Comprehensive integration tests for the ML pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures before running tests."""
        cls.symbol = "AAPL"
        cls.model_types = ["classification", "regression", "quantile_q05", "quantile_q50", "quantile_q95", "survival"]
        
        # Load classification model and preprocessor for reuse
        cls.model, cls.meta = load_model(cls.symbol, "classification")
        cls.preprocessor = Preprocessor.load(os.path.join(DATA_DIR, cls.meta["preprocessor_path"]))
        
        # Create test sample
        cols = cls.meta["feature_columns"]
        cls.X_sample = pd.DataFrame([[0]*len(cols)], columns=cols)
        cls.X_prep = cls.preprocessor.transform(cls.X_sample)

    def test_01_model_registry_load(self):
        """Test 1: Load models from registry and test inference."""
        # Test classification model
        pred = self.model.predict(self.X_prep)
        proba = self.model.predict_proba(self.X_prep)
        
        self.assertIsNotNone(pred)
        self.assertIsNotNone(proba)
        self.assertEqual(len(pred), 1)
        self.assertEqual(len(proba), 1)
        
    def test_02_quantile_models(self):
        """Test 2: Test quantile models and ordering."""
        predictions = {}
        
        for q in ["quantile_q05", "quantile_q50", "quantile_q95"]:
            model, _ = load_model(self.symbol, q)
            pred = model.predict(self.X_prep)[0]
            predictions[q] = pred
        
        q05 = predictions["quantile_q05"]
        q50 = predictions["quantile_q50"] 
        q95 = predictions["quantile_q95"]
        
        # Test quantile ordering: q05 <= q50 <= q95
        self.assertLessEqual(q05, q50, "q05 should be <= q50")
        self.assertLessEqual(q50, q95, "q50 should be <= q95")
        
    def test_03_survival_model(self):
        """Test 3: Test survival model."""
        surv_model, _ = load_model(self.symbol, "survival")
        
        try:
            pred_surv = surv_model.predict_partial_hazard(self.X_prep)
        except:
            pred_surv = surv_model.predict(self.X_prep)
        
        self.assertIsNotNone(pred_surv)
        self.assertGreater(len(pred_surv), 0)
        
    def test_04_metadata_integrity(self):
        """Test 4: Validate metadata integrity."""
        folder = f"data/models/{self.symbol}/classification/{self.meta['version']}/"
        with open(folder + "metadata.json") as f:
            metadata = json.load(f)
        
        required_fields = [
            "symbol","version","model_type","trained_at","metrics",
            "hyperparameters","feature_columns","feature_hash",
            "preprocessor_path","pipeline","model_size_mb",
            "model_hash","schema_version"
        ]
        
        for field in required_fields:
            self.assertIn(field, metadata, f"Missing field: {field}")
            
    def test_05_preprocessor_integrity_hash(self):
        """Test 5: Check preprocessor integrity hash."""
        folder = f"data/models/{self.symbol}/classification/{self.meta['version']}/"
        with open(folder + "metadata.json") as f:
            metadata = json.load(f)
        
        feature_hash_saved = metadata["feature_hash"]
        feature_hash_current = self.preprocessor._feature_hash
        
        self.assertEqual(feature_hash_saved, feature_hash_current, 
                        "Feature hash mismatch - preprocessor consistency failed")
        
    def test_06_all_model_types_load(self):
        """Test 6: Verify all model types can be loaded and used."""
        for model_type in self.model_types:
            with self.subTest(model_type=model_type):
                model, meta = load_model(self.symbol, model_type)
                
                # Test basic prediction
                if model_type == "classification":
                    pred = model.predict(self.X_prep)
                    proba = model.predict_proba(self.X_prep)
                    self.assertIsNotNone(pred)
                    self.assertIsNotNone(proba)
                else:
                    pred = model.predict(self.X_prep)
                    self.assertIsNotNone(pred)
                
                # Test metadata completeness
                self.assertIn("version", meta)
                self.assertIn("model_type", meta)
                self.assertEqual(meta["model_type"], model_type)
                
    def test_07_feature_consistency(self):
        """Test 7: Verify feature consistency across models."""
        base_features = set(self.meta["feature_columns"])
        
        for model_type in self.model_types:
            with self.subTest(model_type=model_type):
                _, meta = load_model(self.symbol, model_type)
                model_features = set(meta["feature_columns"])
                
                self.assertEqual(base_features, model_features, 
                               f"Feature mismatch in {model_type}")
                
    def test_08_model_performance_metrics(self):
        """Test 8: Verify model performance metrics are reasonable."""
        # Test classification metrics
        metrics = self.meta["metrics"]
        
        self.assertIn("accuracy", metrics)
        self.assertIn("f1", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertGreaterEqual(metrics["f1"], 0.0)
        self.assertLessEqual(metrics["f1"], 1.0)
        
        # Test regression metrics
        reg_model, reg_meta = load_model(self.symbol, "regression")
        reg_metrics = reg_meta["metrics"]
        
        self.assertIn("mae", reg_metrics)
        self.assertIn("r2", reg_metrics)
        self.assertGreaterEqual(reg_metrics["mae"], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)