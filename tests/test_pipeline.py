import os
import pandas as pd
import sys
import unittest

# Add project root path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from configs.settings import DATA_DIR
from src.utils.paths import ensure_dir
from src.utils.logger import get_logger
from src.data.fetcher import fetch_stock
from src.data.validator import validate_price_data
from src.features.indicators import compute_all_indicators
from src.features.feature_builder import build_features

class PipelineTests(unittest.TestCase):
    def test_full_pipeline(self):
        logger = get_logger("test_pipeline")
        logger.info("Starting full pipeline test")

        # 1. Ensure data dir exists
        ensure_dir(DATA_DIR)
        self.assertTrue(os.path.exists(DATA_DIR), "DATA_DIR was not created")

        # 2. Fetch stock data
        symbol = "AAPL"
        df = fetch_stock(symbol)
        self.assertIsNotNone(df, "fetch_stock() returned None")
        self.assertFalse(df.empty, "Fetched dataframe is empty")

        # 3. Validate data
        is_valid, message = validate_price_data(df)
        self.assertTrue(is_valid, f"Validator failed: {message}")

        # 4. Run indicators
        df_ind = compute_all_indicators(df)
        self.assertIsNotNone(df_ind, "Indicators returned None")
        self.assertFalse(df_ind.empty, "Indicators returned empty dataframe")

        # 5. Check NaN handling
        self.assertEqual(df_ind.isna().sum().sum(), 0, "Indicators left NaN values")

        # 6. Check index type
        self.assertIsInstance(df_ind.index, pd.DatetimeIndex, "Index is not datetime")

        # 7. Data length sanity check
        self.assertGreater(len(df_ind), 50, "Indicator output too small – check rolling windows")

        # 9. Check CSV saved
        csv_path = f"{DATA_DIR}/{symbol}.csv"
        self.assertTrue(os.path.exists(csv_path), "CSV file not saved")

        # 10. Check Parquet saved
        parquet_path = f"{DATA_DIR}/{symbol}.parquet"
        self.assertTrue(os.path.exists(parquet_path), "Parquet file not saved")

        logger.info("Full pipeline test passed successfully")

if __name__ == "__main__":
    unittest.main()
