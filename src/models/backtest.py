import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

from src.models.inference import predict_for_symbol, batch_predict, warmup_models
from src.data.fetcher import fetch_stock
from src.utils.logger import get_logger
from configs.settings import DATA_DIR

logger = get_logger("backtest")


class TradeOutcome(Enum):
    """Enumeration of possible trade outcomes."""
    WIN = "WIN"
    LOSS = "LOSS"
    ACTIVE = "ACTIVE"


@dataclass
class Trade:
    """Represents a single trade in the backtest."""
    symbol: str
    entry_date: datetime
    exit_date: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    signal: str  # BUY or SELL
    confidence: float
    target_price: float
    stop_price: float
    quantity: int = 1
    holding_days: Optional[int] = None
    exit_reason: Optional[str] = None  # TARGET, STOP, TIME, ACTIVE
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    outcome: TradeOutcome = TradeOutcome.ACTIVE

    def close_trade(self, exit_price: float, exit_date: datetime,
                   exit_reason: str, holding_days: int):
        """Close the trade and calculate P&L with transaction costs."""
        self.exit_price = exit_price
        self.exit_date = exit_date
        self.exit_reason = exit_reason
        self.holding_days = holding_days

        # Transaction costs (realistic trading costs)
        commission_rate = 0.0005  # 0.05% commission
        slippage_rate = 0.0003    # 0.03% slippage
        
        entry_commission = self.entry_price * commission_rate * self.quantity
        entry_slippage = self.entry_price * slippage_rate * self.quantity
        exit_commission = exit_price * commission_rate * self.quantity
        exit_slippage = exit_price * slippage_rate * self.quantity
        
        total_costs = entry_commission + entry_slippage + exit_commission + exit_slippage

        # Calculate P&L based on signal direction
        if self.signal == "BUY":
            self.pnl = (exit_price - self.entry_price) * self.quantity - total_costs
            self.pnl_pct = ((exit_price / self.entry_price) - 1) - (total_costs / (self.entry_price * self.quantity))
        else:  # SELL
            self.pnl = (self.entry_price - exit_price) * self.quantity - total_costs
            self.pnl_pct = ((self.entry_price / exit_price) - 1) - (total_costs / (self.entry_price * self.quantity))

        # Determine outcome
        if self.pnl > 0:
            self.outcome = TradeOutcome.WIN
        elif self.pnl < 0:
            self.outcome = TradeOutcome.LOSS
        else:
            self.outcome = TradeOutcome.ACTIVE  # Breakeven


@dataclass
class BacktestResult:
    """Container for backtest results."""
    symbol: str
    start_date: datetime
    end_date: datetime
    trades: List[Trade] = field(default_factory=list)
    equity_curve: List[Tuple[datetime, float]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0


def simulate_trade(entry_price: float, future_prices: pd.DataFrame,
                  target: float, stop: float, max_holding_days: int = 30,
                  signal: str = "BUY") -> Dict[str, Any]:
    """
    Simulate a single trade from entry to exit.

    Args:
        entry_price: Price at which trade was entered
        future_prices: DataFrame with future OHLC data
        target: Target price for profit taking
        stop: Stop loss price
        max_holding_days: Maximum days to hold the trade
        signal: BUY or SELL

    Returns:
        Dict with trade simulation results
    """
    if future_prices.empty:
        return {
            "exit_price": entry_price,
            "exit_reason": "NO_DATA",
            "holding_days": 0,
            "pnl": 0.0,
            "pnl_pct": 0.0
        }

    # For BUY signals: target > entry, stop < entry
    # For SELL signals: target < entry, stop > entry
    if signal == "BUY":
        profit_condition = lambda high, low: high >= target
        loss_condition = lambda high, low: low <= stop
    else:  # SELL
        profit_condition = lambda high, low: low <= target
        loss_condition = lambda high, low: high >= stop

    # Simulate day by day
    for day_idx, (_, row) in enumerate(future_prices.iterrows()):
        high = row['High']
        low = row['Low']
        close = row['Close']

        # Check if we've exceeded max holding days
        if day_idx >= max_holding_days:
            exit_price = close
            exit_reason = "TIME"
            holding_days = day_idx + 1
            break

        # Check for target hit
        if profit_condition(high, low):
            exit_price = target
            exit_reason = "TARGET"
            holding_days = day_idx + 1
            break

        # Check for stop hit
        if loss_condition(high, low):
            exit_price = stop
            exit_reason = "STOP"
            holding_days = day_idx + 1
            break

    else:
        # Trade still active at end of data
        exit_price = future_prices.iloc[-1]['Close']
        exit_reason = "ACTIVE"
        holding_days = len(future_prices)

    # Calculate P&L
    if signal == "BUY":
        pnl = exit_price - entry_price
        pnl_pct = pnl / entry_price
    else:  # SELL
        pnl = entry_price - exit_price
        pnl_pct = pnl / entry_price

    return {
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "holding_days": holding_days,
        "pnl": pnl,
        "pnl_pct": pnl_pct
    }


def run_backtest(symbol: str, df: pd.DataFrame = None, models_cached: bool = True,
                start_date: str = None, end_date: str = None,
                initial_capital: float = 10000.0, max_holding_days: int = 30,
                confidence_threshold: float = 0.0) -> BacktestResult:
    """
    Run complete backtest simulation.

    Args:
        symbol: Stock symbol
        df: Historical data DataFrame, or None to fetch
        models_cached: Whether to use cached models
        start_date: Start date for backtest (YYYY-MM-DD)
        end_date: End date for backtest (YYYY-MM-DD)
        initial_capital: Starting capital
        max_holding_days: Maximum holding period
        confidence_threshold: Minimum confidence to take trade

    Returns:
        BacktestResult with complete simulation results
    """
    logger.info(f"Starting backtest for {symbol}")

    # Fetch data if not provided
    if df is None:
        df = fetch_stock(symbol)
        if df is None or df.empty:
            raise ValueError(f"Could not fetch data for {symbol}")

    # Filter date range if specified
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]

    if len(df) < 200:
        raise ValueError(f"Insufficient data for backtest: {len(df)} rows")

    # Initialize result
    result = BacktestResult(
        symbol=symbol,
        start_date=df.index[0].to_pydatetime(),
        end_date=df.index[-1].to_pydatetime()
    )

    # Warm up models if requested
    if models_cached:
        warmup_models(symbol)

    # Initialize equity
    current_capital = initial_capital
    equity_curve = [(df.index[0], current_capital)]
    active_trade = None

    # Minimum data needed for predictions
    min_lookback = 200

    # Loop through each day
    for i in range(min_lookback, len(df)):
        current_date = df.index[i]
        current_row = df.iloc[i]

        # Close any active trade that has exceeded max holding days
        if active_trade and (current_date - active_trade.entry_date).days >= max_holding_days:
            # Simulate exit at current close
            exit_simulation = simulate_trade(
                active_trade.entry_price,
                df.iloc[i:i+1],  # Just current day
                active_trade.target_price,
                active_trade.stop_price,
                max_holding_days=1,
                signal=active_trade.signal
            )

            active_trade.close_trade(
                exit_simulation["exit_price"],
                current_date,
                "TIME",
                exit_simulation["holding_days"]
            )

            # Update capital
            current_capital += active_trade.pnl
            result.trades.append(active_trade)
            
            logger.info(f"Closed trade due to time: P&L = {active_trade.pnl:.2f}")
            active_trade = None

        # Get prediction for current day using data up to previous day
        historical_df = df.iloc[:i]

        try:
            pred = predict_for_symbol(symbol, historical_df)

            if "error" in pred:
                logger.warning(f"Prediction error at {current_date}: {pred['error']}")
                continue

            signal = pred.get("signal", "HOLD")
            confidence = pred.get("confidence", 0.0)

            # Only take BUY/SELL signals above confidence threshold
            if signal in ["BUY", "SELL"] and confidence >= confidence_threshold and active_trade is None:
                # Enter trade at next day's open (realistic simulation)
                if i + 1 < len(df):
                    entry_date = df.index[i + 1]
                    entry_price = df.iloc[i + 1]["Open"]

                    # Get target and stop from prediction
                    target_price = pred.get("target", entry_price * 1.05)
                    stop_price = pred.get("stop", entry_price * 0.95)

                    # Risk-based position sizing (professional standard)
                    risk_per_trade = 0.02  # Risk 2% of capital per trade
                    risk_amount = current_capital * risk_per_trade
                    risk_per_share = abs(entry_price - stop_price)
                    quantity = int(risk_amount / risk_per_share) if risk_per_share > 0 else 1
                    quantity = max(1, quantity)  # At least 1 share

                    # Create trade
                    active_trade = Trade(
                        symbol=symbol,
                        entry_date=entry_date,
                        exit_date=None,
                        entry_price=entry_price,
                        exit_price=None,
                        signal=signal,
                        confidence=confidence,
                        target_price=target_price,
                        stop_price=stop_price,
                        quantity=quantity
                    )

                    logger.info(f"Opened {signal} trade at {entry_price:.2f} on {entry_date.date()}")

        except Exception as e:
            logger.error(f"Error getting prediction for {current_date}: {e}")
            continue

        # Update equity curve
        equity_curve.append((current_date, current_capital))

    # Close any remaining active trade
    if active_trade:
        # Simulate holding to end of data
        remaining_df = df[df.index >= active_trade.entry_date]
        if not remaining_df.empty:
            exit_simulation = simulate_trade(
                active_trade.entry_price,
                remaining_df,
                active_trade.target_price,
                active_trade.stop_price,
                max_holding_days=max_holding_days,
                signal=active_trade.signal
            )

            active_trade.close_trade(
                exit_simulation["exit_price"],
                df.index[-1],
                exit_simulation["exit_reason"],
                exit_simulation["holding_days"]
            )

            current_capital += active_trade.pnl
            result.trades.append(active_trade)
            equity_curve.append((df.index[-1], current_capital))

    # Update result
    result.equity_curve = equity_curve
    result.total_trades = len(result.trades)
    result.winning_trades = sum(1 for t in result.trades if t.outcome == TradeOutcome.WIN)
    result.losing_trades = sum(1 for t in result.trades if t.outcome == TradeOutcome.LOSS)
    result.total_pnl = sum(t.pnl for t in result.trades if t.pnl is not None)

    # Compute metrics
    result.metrics = compute_metrics(result.trades, result.equity_curve, initial_capital)

    logger.info(f"Backtest completed for {symbol}: {result.total_trades} trades, P&L = {result.total_pnl:.2f}")

    return result


def compute_metrics(trades: List[Trade], equity_curve: List[Tuple[datetime, float]],
                   initial_capital: float) -> Dict[str, Any]:
    """
    Compute comprehensive performance metrics.

    Args:
        trades: List of completed trades
        equity_curve: List of (date, equity) tuples
        initial_capital: Starting capital

    Returns:
        Dict of performance metrics
    """
    if not trades:
        return {
            "win_rate": 0.0,
            "total_trades": 0,
            "total_pnl": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "expectancy": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "cagr": 0.0,
            "avg_holding_days": 0.0,
            "trade_frequency": 0.0
        }

    # Basic trade metrics
    completed_trades = [t for t in trades if t.outcome != TradeOutcome.ACTIVE]
    winning_trades = [t for t in completed_trades if t.outcome == TradeOutcome.WIN]
    losing_trades = [t for t in completed_trades if t.outcome == TradeOutcome.LOSS]

    win_rate = len(winning_trades) / len(completed_trades) if completed_trades else 0.0

    total_pnl = sum(t.pnl for t in completed_trades)
    avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0.0
    avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0.0

    # Expectancy = (Win Rate * Avg Win) - (Loss Rate * Avg Loss)
    loss_rate = 1 - win_rate
    expectancy = (win_rate * avg_win) - (loss_rate * abs(avg_loss))

    # Profit Factor = Gross Profit / Gross Loss
    gross_profit = sum(t.pnl for t in winning_trades)
    gross_loss = abs(sum(t.pnl for t in losing_trades))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Average holding time
    avg_holding_days = np.mean([t.holding_days for t in completed_trades if t.holding_days])

    # Trade frequency (trades per year)
    if len(equity_curve) > 1:
        total_days = (equity_curve[-1][0] - equity_curve[0][0]).days
        trade_frequency = len(completed_trades) / (total_days / 365.25) if total_days > 0 else 0
    else:
        trade_frequency = 0

    # Sharpe Ratio and Max Drawdown from equity curve
    if len(equity_curve) > 1:
        # Convert to returns
        equity_values = [eq for _, eq in equity_curve]
        returns = np.diff(equity_values) / equity_values[:-1]

        if len(returns) > 0:
            # Annualized Sharpe (assuming daily returns)
            sharpe_ratio = np.sqrt(252) * np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0.0

            # Max Drawdown
            peak = equity_values[0]
            max_drawdown = 0.0
            for eq in equity_values:
                if eq > peak:
                    peak = eq
                drawdown = (peak - eq) / peak
                max_drawdown = max(max_drawdown, drawdown)
        else:
            sharpe_ratio = 0.0
            max_drawdown = 0.0
    else:
        sharpe_ratio = 0.0
        max_drawdown = 0.0

    # CAGR (Compound Annual Growth Rate)
    if len(equity_curve) > 1:
        start_eq = equity_curve[0][1]
        end_eq = equity_curve[-1][1]
        years = (equity_curve[-1][0] - equity_curve[0][0]).days / 365.25
        cagr = (end_eq / start_eq) ** (1 / years) - 1 if years > 0 else 0.0
    else:
        cagr = 0.0

    return {
        "win_rate": round(win_rate, 4),
        "total_trades": len(completed_trades),
        "total_pnl": round(total_pnl, 2),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "expectancy": round(expectancy, 2),
        "sharpe_ratio": round(sharpe_ratio, 4),
        "max_drawdown": round(max_drawdown, 4),
        "profit_factor": round(profit_factor, 4),
        "cagr": round(cagr, 4),
        "avg_holding_days": round(avg_holding_days, 2),
        "trade_frequency": round(trade_frequency, 2)
    }


def backtest_summary(bt_result: BacktestResult) -> Dict[str, Any]:
    """
    Convert backtest results to dashboard-friendly format.

    Args:
        bt_result: BacktestResult object

    Returns:
        Dict formatted for dashboard consumption
    """
    # Convert equity curve to list of dicts
    equity_data = [
        {"date": date.isoformat(), "equity": round(equity, 2)}
        for date, equity in bt_result.equity_curve
    ]

    # Convert trades to list of dicts
    trades_data = []
    for trade in bt_result.trades:
        trade_dict = {
            "symbol": trade.symbol,
            "entry_date": trade.entry_date.isoformat() if trade.entry_date else None,
            "exit_date": trade.exit_date.isoformat() if trade.exit_date else None,
            "entry_price": round(trade.entry_price, 2),
            "exit_price": round(trade.exit_price, 2) if trade.exit_price else None,
            "signal": trade.signal,
            "confidence": round(trade.confidence, 3),
            "target_price": round(trade.target_price, 2),
            "stop_price": round(trade.stop_price, 2),
            "holding_days": trade.holding_days,
            "exit_reason": trade.exit_reason,
            "pnl": round(trade.pnl, 2) if trade.pnl else None,
            "pnl_pct": round(trade.pnl_pct, 4) if trade.pnl_pct else None,
            "outcome": trade.outcome.value
        }
        trades_data.append(trade_dict)

    # Holding time distribution
    holding_times = [t.holding_days for t in bt_result.trades if t.holding_days is not None]
    holding_distribution = {}
    if holding_times:
        for days in range(1, max(holding_times) + 1):
            count = sum(1 for h in holding_times if h == days)
            if count > 0:
                holding_distribution[str(days)] = count

    # Confidence vs outcome analysis
    confidence_analysis = {
        "high_confidence_win_rate": 0.0,
        "low_confidence_win_rate": 0.0,
        "confidence_threshold": 0.7
    }

    high_conf_trades = [t for t in bt_result.trades if t.confidence >= 0.7 and t.outcome != TradeOutcome.ACTIVE]
    low_conf_trades = [t for t in bt_result.trades if t.confidence < 0.7 and t.outcome != TradeOutcome.ACTIVE]

    if high_conf_trades:
        confidence_analysis["high_confidence_win_rate"] = sum(1 for t in high_conf_trades if t.outcome == TradeOutcome.WIN) / len(high_conf_trades)

    if low_conf_trades:
        confidence_analysis["low_confidence_win_rate"] = sum(1 for t in low_conf_trades if t.outcome == TradeOutcome.WIN) / len(low_conf_trades)

    return {
        "symbol": bt_result.symbol,
        "backtest_period": {
            "start": bt_result.start_date.isoformat(),
            "end": bt_result.end_date.isoformat()
        },
        "summary": {
            "total_trades": bt_result.total_trades,
            "winning_trades": bt_result.winning_trades,
            "losing_trades": bt_result.losing_trades,
            "win_rate": bt_result.metrics.get("win_rate", 0.0),
            "total_pnl": bt_result.metrics.get("total_pnl", 0.0),
            "sharpe_ratio": bt_result.metrics.get("sharpe_ratio", 0.0),
            "max_drawdown": bt_result.metrics.get("max_drawdown", 0.0),
            "profit_factor": bt_result.metrics.get("profit_factor", 0.0),
            "expectancy": bt_result.metrics.get("expectancy", 0.0)
        },
        "equity_curve": equity_data,
        "trades": trades_data,
        "holding_distribution": holding_distribution,
        "confidence_analysis": confidence_analysis,
        "generated_at": datetime.now().isoformat() + "Z"
    }


# Export main functions
__all__ = ["run_backtest", "compute_metrics", "backtest_summary", "BacktestResult", "Trade", "TradeOutcome"]
