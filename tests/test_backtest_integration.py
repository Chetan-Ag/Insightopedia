import os
import sys
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from src.models.backtest import run_backtest, backtest_summary
from src.data.fetcher import fetch_stock
from src.utils.logger import get_logger

logger = get_logger("backtest_integration_test")

def test_backtest_integration():
    """Test backtest with real data and models."""
    symbol = "AAPL"
    
    logger.info(f"Fetching data for {symbol}...")
    df = fetch_stock(symbol)
    
    if df is None or len(df) < 300:
        logger.error(f"Insufficient data for {symbol}")
        return
    
    logger.info(f"Running backtest on {len(df)} rows...")
    result = run_backtest(
        symbol=symbol,
        df=df,
        initial_capital=10000.0,
        max_holding_days=21,
        confidence_threshold=0.55,
        models_cached=False
    )
    
    logger.info(f"\n{'='*60}")
    logger.info(f"BACKTEST RESULTS FOR {symbol}")
    logger.info(f"{'='*60}")
    
    summary = backtest_summary(result)
    
    logger.info(f"\nPeriod: {summary['backtest_period']['start']} to {summary['backtest_period']['end']}")
    logger.info(f"Total Trades: {summary['summary']['total_trades']}")
    logger.info(f"Win Rate: {summary['summary']['win_rate']:.2%}")
    logger.info(f"Total P&L: ${summary['summary']['total_pnl']:.2f}")
    logger.info(f"Max Drawdown: {summary['summary']['max_drawdown']:.2%}")
    logger.info(f"Sharpe Ratio: {summary['summary']['sharpe_ratio']:.2f}")
    logger.info(f"Profit Factor: {summary['summary']['profit_factor']:.2f}")
    logger.info(f"Expectancy: ${summary['summary']['expectancy']:.2f}")
    
    if summary['summary']['total_trades'] > 0:
        logger.info(f"\nAverage Win: ${summary['summary']['avg_win']:.2f}")
        logger.info(f"Average Loss: ${summary['summary']['avg_loss']:.2f}")
        logger.info(f"Avg Holding Days: {summary['summary']['avg_holding_days']:.1f}")
        
        logger.info(f"\nExit Reasons:")
        for reason, count in summary['summary']['exit_reasons'].items():
            logger.info(f"  {reason}: {count}")
    
    logger.info(f"\n{'='*60}")
    logger.info("✓ Backtest integration test completed successfully!")
    logger.info(f"{'='*60}\n")

if __name__ == "__main__":
    test_backtest_integration()
