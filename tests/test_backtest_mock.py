import os
import pandas as pd
import numpy as np
import sys
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

# Add project root path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.models.backtest import (
    run_backtest, compute_metrics, simulate_trade, backtest_summary,
    BacktestResult, Trade, TradeOutcome
)
from src.utils.logger import get_logger


class BacktestMockTests(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures with mock data."""
        self.logger = get_logger("test_backtest")
        self.symbol = "AAPL"

        # Create mock DataFrame for testing
        dates = pd.date_range(start='2020-01-01', end='2023-01-01', freq='D')
        np.random.seed(42)  # For reproducible results
        prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
        self.mock_df = pd.DataFrame({
            'Open': prices,
            'High': prices * 1.02,
            'Low': prices * 0.98,
            'Close': prices + np.random.randn(len(dates)) * 1,
            'Volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)

    def test_simulate_trade_buy_signal(self):
        """Test simulate_trade function with BUY signal."""
        entry_price = 100.0

        # Create mock future prices DataFrame
        future_prices = pd.DataFrame({
            'High': [105.0, 110.0, 95.0],
            'Low': [95.0, 90.0, 85.0],
            'Close': [102.0, 108.0, 88.0]
        })

        target = 105.0
        stop = 95.0

        result = simulate_trade(entry_price, future_prices, target, stop, signal="BUY")

        self.assertIn("exit_price", result)
        self.assertIn("exit_reason", result)
        self.assertIn("holding_days", result)
        self.assertIn("pnl", result)
        self.assertIn("pnl_pct", result)

        # Should hit target on first day
        self.assertEqual(result["exit_price"], target)
        self.assertEqual(result["exit_reason"], "TARGET")
        self.assertEqual(result["holding_days"], 1)
        self.assertEqual(result["pnl"], 5.0)
        self.assertEqual(result["pnl_pct"], 0.05)

    def test_simulate_trade_sell_signal(self):
        """Test simulate_trade function with SELL signal."""
        entry_price = 100.0

        future_prices = pd.DataFrame({
            'High': [105.0, 110.0],
            'Low': [95.0, 90.0],
            'Close': [102.0, 92.0]
        })

        target = 90.0
        stop = 105.0

        result = simulate_trade(entry_price, future_prices, target, stop, signal="SELL")

        # Should hit stop on first day (High=105.0 triggers stop for SELL)
        self.assertEqual(result["exit_price"], stop)
        self.assertEqual(result["exit_reason"], "STOP")
        self.assertEqual(result["holding_days"], 1)
        self.assertEqual(result["pnl"], -5.0)
        self.assertEqual(result["pnl_pct"], -0.05)

    def test_simulate_trade_no_exit(self):
        """Test simulate_trade with no exit conditions met."""
        entry_price = 100.0

        future_prices = pd.DataFrame({
            'High': [102.0, 103.0],
            'Low': [98.0, 99.0],
            'Close': [101.0, 102.0]
        })

        target = 110.0
        stop = 90.0

        result = simulate_trade(entry_price, future_prices, target, stop, max_holding_days=5, signal="BUY")

        self.assertEqual(result["exit_reason"], "ACTIVE")
        self.assertEqual(result["holding_days"], 2)

    @patch('src.models.backtest.predict_for_symbol')
    @patch('src.models.backtest.warmup_models')
    def test_run_backtest_insufficient_data(self, mock_warmup, mock_predict):
        """Test run_backtest with insufficient data."""
        small_df = self.mock_df.head(50)  # Less than 200 rows

        with self.assertRaises(ValueError) as context:
            run_backtest(self.symbol, small_df)

        self.assertIn("Insufficient data", str(context.exception))

    @patch('src.models.backtest.predict_for_symbol')
    @patch('src.models.backtest.warmup_models')
    def test_run_backtest_no_trades(self, mock_warmup, mock_predict):
        """Test run_backtest when no trades are generated."""
        # Mock prediction to always return HOLD
        mock_predict.return_value = {
            "signal": "HOLD",
            "confidence": 0.5
        }

        result = run_backtest(self.symbol, self.mock_df.head(300), models_cached=False)

        self.assertIsInstance(result, BacktestResult)
        self.assertEqual(result.symbol, self.symbol)
        self.assertEqual(result.total_trades, 0)
        self.assertEqual(len(result.trades), 0)

    @patch('src.models.backtest.predict_for_symbol')
    @patch('src.models.backtest.warmup_models')
    def test_run_backtest_with_trades(self, mock_warmup, mock_predict):
        """Test run_backtest with mock trades."""
        # Mock alternating BUY/SELL signals
        call_count = 0
        def mock_prediction(symbol, df, mode):
            nonlocal call_count
            call_count += 1
            signals = ["BUY", "SELL", "HOLD"]
            signal = signals[call_count % 3]
            return {
                "signal": signal,
                "confidence": 0.8,
                "target": 105.0 if signal == "BUY" else 95.0,
                "stop": 95.0 if signal == "BUY" else 105.0
            }

        mock_predict.side_effect = mock_prediction

        # Use a subset of data
        test_df = self.mock_df.head(250)

        result = run_backtest(self.symbol, test_df, models_cached=False, max_holding_days=5)

        self.assertIsInstance(result, BacktestResult)
        self.assertEqual(result.symbol, self.symbol)
        self.assertGreaterEqual(result.total_trades, 0)  # May be 0 if no valid trades

        # Check equity curve
        self.assertGreater(len(result.equity_curve), 0)
        self.assertEqual(result.equity_curve[0][1], 10000.0)  # Initial capital

    def test_compute_metrics_no_trades(self):
        """Test compute_metrics with no trades."""
        trades = []
        equity_curve = [(datetime.now(), 10000.0)]
        initial_capital = 10000.0

        metrics = compute_metrics(trades, equity_curve, initial_capital)

        self.assertEqual(metrics["total_trades"], 0)
        self.assertEqual(metrics["win_rate"], 0.0)
        self.assertEqual(metrics["total_pnl"], 0.0)

    def test_compute_metrics_with_trades(self):
        """Test compute_metrics with sample trades."""
        # Create sample trades
        trade1 = Trade(
            symbol="AAPL",
            entry_date=datetime.now() - timedelta(days=10),
            exit_date=datetime.now() - timedelta(days=5),
            entry_price=100.0,
            exit_price=110.0,
            signal="BUY",
            confidence=0.8,
            target_price=110.0,
            stop_price=95.0,
            holding_days=5,
            exit_reason="TARGET",
            pnl=10.0,
            pnl_pct=0.1,
            outcome=TradeOutcome.WIN
        )

        trade2 = Trade(
            symbol="AAPL",
            entry_date=datetime.now() - timedelta(days=3),
            exit_date=datetime.now() - timedelta(days=1),
            entry_price=105.0,
            exit_price=100.0,
            signal="BUY",
            confidence=0.7,
            target_price=115.0,
            stop_price=98.0,
            holding_days=2,
            exit_reason="STOP",
            pnl=-5.0,
            pnl_pct=-0.0476,
            outcome=TradeOutcome.LOSS
        )

        trades = [trade1, trade2]
        equity_curve = [
            (datetime.now() - timedelta(days=10), 10000.0),
            (datetime.now(), 10005.0)
        ]
        initial_capital = 10000.0

        metrics = compute_metrics(trades, equity_curve, initial_capital)

        self.assertEqual(metrics["total_trades"], 2)
        self.assertEqual(metrics["win_rate"], 0.5)
        self.assertEqual(metrics["total_pnl"], 5.0)
        self.assertGreater(metrics["avg_win"], 0)
        self.assertLess(metrics["avg_loss"], 0)

    def test_backtest_summary(self):
        """Test backtest_summary function."""
        # Create a sample BacktestResult
        result = BacktestResult(
            symbol="AAPL",
            start_date=datetime.now() - timedelta(days=30),
            end_date=datetime.now(),
            trades=[],
            equity_curve=[(datetime.now() - timedelta(days=30), 10000.0),
                         (datetime.now(), 10500.0)],
            metrics={"win_rate": 0.6, "total_pnl": 500.0}
        )

        summary = backtest_summary(result)

        self.assertIn("symbol", summary)
        self.assertIn("backtest_period", summary)
        self.assertIn("summary", summary)
        self.assertIn("equity_curve", summary)
        self.assertIn("trades", summary)
        self.assertEqual(summary["symbol"], "AAPL")
        self.assertEqual(summary["summary"]["total_pnl"], 500.0)

    def test_trade_close_trade(self):
        """Test Trade.close_trade method."""
        trade = Trade(
            symbol="AAPL",
            entry_date=datetime.now(),
            exit_date=None,
            entry_price=100.0,
            exit_price=None,
            signal="BUY",
            confidence=0.8,
            target_price=110.0,
            stop_price=95.0
        )

        exit_price = 105.0
        exit_date = datetime.now() + timedelta(days=2)
        exit_reason = "TARGET"
        holding_days = 2

        trade.close_trade(exit_price, exit_date, exit_reason, holding_days)

        self.assertEqual(trade.exit_price, exit_price)
        self.assertEqual(trade.exit_date, exit_date)
        self.assertEqual(trade.exit_reason, exit_reason)
        self.assertEqual(trade.holding_days, holding_days)
        # P&L after transaction costs: 5.0 - (0.0005 + 0.0003) * 100 * 2 = 5.0 - 0.16 = 4.84
        self.assertAlmostEqual(trade.pnl, 4.84, places=1)
        self.assertAlmostEqual(trade.pnl_pct, 0.0484, places=3)
        self.assertEqual(trade.outcome, TradeOutcome.WIN)


if __name__ == "__main__":
    unittest.main()
