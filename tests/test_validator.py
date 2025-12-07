import unittest
import pandas as pd
import numpy as np

from src.data.validator import validate_price_data


class ValidatorTests(unittest.TestCase):
    def make_valid_df(self, n=200):
        idx = pd.date_range(start="2020-01-01", periods=n, freq="D")
        data = {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 105.0),
            "Low": np.full(n, 95.0),
            "Close": np.full(n, 100.5),
            "Volume": np.full(n, 1000, dtype=float),
        }
        df = pd.DataFrame(data, index=idx)
        return df

    def test_empty_dataframe_is_invalid(self):
        df = pd.DataFrame()
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Dataframe is empty. Invalid ticker or failed download.")

    def test_none_input_is_invalid(self):
        is_valid, msg = validate_price_data(None)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Dataframe is empty. Invalid ticker or failed download.")

    def test_missing_required_column(self):
        df = self.make_valid_df()
        df = df.drop(columns=["Volume"])  # Remove one required column
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Missing column: Volume")

    def test_nan_values_detected(self):
        df = self.make_valid_df()
        df.loc[df.index[0], "Open"] = np.nan
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Data contains NaN values.")

    def test_infinite_values_detected(self):
        df = self.make_valid_df()
        df.loc[df.index[0], "Open"] = np.inf
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Data contains infinite values.")

    def test_index_must_be_datetime(self):
        df = self.make_valid_df()
        df.index = pd.RangeIndex(start=0, stop=len(df), step=1)
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Index is not a DatetimeIndex.")

    def test_index_must_be_sorted(self):
        df = self.make_valid_df()
        # Make index unsorted by swapping first two timestamps
        idx = list(df.index)
        idx[0], idx[1] = idx[1], idx[0]
        df.index = pd.DatetimeIndex(idx)
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Datetime index is not sorted.")

    def test_duplicate_timestamps_detected(self):
        df = self.make_valid_df()
        idx = list(df.index)
        idx[10] = idx[9]  # create a duplicate while keeping overall non-decreasing order
        df.index = pd.DatetimeIndex(idx)
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Duplicate timestamps detected.")

    def test_non_positive_prices_invalid(self):
        df = self.make_valid_df()
        df.loc[df.index[0], "Low"] = 0  # zero or negative not allowed
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Price values must be positive.")

    def test_high_less_than_low_invalid(self):
        df = self.make_valid_df()
        df.loc[df.index[0], "High"] = 90
        df.loc[df.index[0], "Low"] = 95
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "High < Low detected — invalid data.")

    def test_minimum_length_required(self):
        df = self.make_valid_df(n=199)
        is_valid, msg = validate_price_data(df)
        self.assertFalse(is_valid)
        self.assertEqual(msg, "Not enough historical data (minimum 200 rows required).")

    def test_valid_dataframe_passes(self):
        df = self.make_valid_df(n=220)
        is_valid, msg = validate_price_data(df)
        self.assertTrue(is_valid)
        self.assertEqual(msg, "Data OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
