import unittest
from unittest.mock import patch, MagicMock
import pandas as pd

from src.data.fetcher import fetch_stock


class FetcherTests(unittest.TestCase):
    def setUp(self):
        # Create a small valid DataFrame with a DatetimeIndex
        self.idx = pd.date_range("2021-01-01", periods=3, freq="D")
        self.valid_df = pd.DataFrame(
            {
                "Open": [1.0, 2.0, 3.0],
                "High": [1.5, 2.5, 3.5],
                "Low": [0.5, 1.5, 2.5],
                "Close": [1.2, 2.2, 3.2],
                "Volume": [100, 200, 300],
            },
            index=self.idx,
        )

    @patch("src.data.fetcher.ensure_dir")
    @patch("src.data.fetcher.yf.download")
    def test_returns_none_when_download_empty(self, mock_download, mock_ensure_dir):
        mock_download.return_value = pd.DataFrame()
        result = fetch_stock("AAPL")
        self.assertIsNone(result)
        mock_ensure_dir.assert_called_once()
        mock_download.assert_called_once()

    @patch("src.data.fetcher.ensure_dir")
    @patch("src.data.fetcher.yf.download")
    def test_saves_csv_and_parquet_on_success(self, mock_download, mock_ensure_dir):
        mock_download.return_value = self.valid_df.copy()

        with patch.object(pd.DataFrame, "to_csv") as to_csv, \
             patch.object(pd.DataFrame, "to_parquet") as to_parquet:
            result = fetch_stock("AAPL")

        self.assertIsInstance(result, pd.DataFrame)
        to_csv.assert_called_once()
        to_parquet.assert_called_once()
        mock_ensure_dir.assert_called_once()
        mock_download.assert_called_once()

    @patch("src.data.fetcher.ensure_dir")
    @patch("src.data.fetcher.yf.download")
    def test_converts_date_column_to_index(self, mock_download, mock_ensure_dir):
        # Create a DataFrame with a non-datetime index and a Date column
        df = self.valid_df.reset_index().rename(columns={"index": "Date"})
        mock_download.return_value = df

        with patch.object(pd.DataFrame, "to_csv") as to_csv, \
             patch.object(pd.DataFrame, "to_parquet") as to_parquet:
            result = fetch_stock("MSFT")

        self.assertIsInstance(result.index, pd.DatetimeIndex)
        to_csv.assert_called_once()
        to_parquet.assert_called_once()

    @patch("src.data.fetcher.ensure_dir")
    @patch("src.data.fetcher.yf.download")
    def test_attempts_to_coerce_index_to_datetime(self, mock_download, mock_ensure_dir):
        # Non-datetime index without Date column; should attempt coercion
        df = self.valid_df.copy()
        df.index = ["a", "b", "c"]
        mock_download.return_value = df

        with patch.object(pd.DataFrame, "to_csv") as to_csv, \
             patch.object(pd.DataFrame, "to_parquet") as to_parquet:
            result = fetch_stock("GOOG")

        # After coercion, invalid strings become NaT but index type is DatetimeIndex
        self.assertIsInstance(result.index, pd.DatetimeIndex)
        to_csv.assert_called_once()
        to_parquet.assert_called_once()

    @patch("src.data.fetcher.ensure_dir")
    @patch("src.data.fetcher.yf.download")
    def test_logs_info_and_error_paths(self, mock_download, mock_ensure_dir):
        # Verify that info and error logs are called appropriately
        mock_download.return_value = pd.DataFrame()  # triggers error path

        with patch("src.data.fetcher.logger") as mock_logger:
            result_none = fetch_stock("TSLA")
            self.assertIsNone(result_none)
            mock_logger.info.assert_any_call("Fetching data for TSLA...")
            mock_logger.error.assert_called()

        # Success path logs file saves
        mock_download.return_value = self.valid_df.copy()
        with patch("src.data.fetcher.logger") as mock_logger, \
             patch.object(pd.DataFrame, "to_csv") as to_csv, \
             patch.object(pd.DataFrame, "to_parquet") as to_parquet:
            result_df = fetch_stock("TSLA")
            self.assertIsInstance(result_df, pd.DataFrame)
            self.assertTrue(mock_logger.info.call_count >= 3)  # fetch + two save logs


if __name__ == "__main__":
    unittest.main(verbosity=2)
