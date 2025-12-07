# Trading Strategy & Risk Management

## 📋 Table of Contents
1. [Trading Strategy Overview](#trading-strategy-overview)
2. [Entry Strategy](#entry-strategy)
3. [Exit Strategy](#exit-strategy)
4. [Risk Management](#risk-management)
5. [Position Sizing](#position-sizing)
6. [Complete Formulas](#complete-formulas)

---

## 🎯 Trading Strategy Overview

Insightopedia implements a **probability-based, risk-managed** trading strategy that combines:
- AI predictions (BUY/HOLD/SELL signals)
- Technical analysis confirmation
- Quantitative risk management
- Dynamic position sizing

### Strategy Type
**Swing Trading** with 3-7 day holding periods

### Core Principles
1. **Probability-Driven**: Trade only when confidence > threshold
2. **Risk-First**: Define stop-loss before entry
3. **Asymmetric Risk-Reward**: Target RR ratio ≥ 1.5:1
4. **Position Sizing**: Risk fixed % of capital per trade
5. **Diversification**: Multiple uncorrelated positions

---

## 🚀 Entry Strategy

### Signal Generation

#### Step 1: Model Predictions
```python
# Get predictions from all models
classification_output = {
    "signal": "BUY",
    "confidence": 0.65,
    "probabilities": {"BUY": 0.65, "HOLD": 0.30, "SELL": 0.05}
}

regression_output = {
    "expected_return": 0.0236  # 2.36%
}

quantile_output = {
    "q05": -0.02,  # Pessimistic
    "q50": 0.018,  # Expected
    "q95": 0.04    # Optimistic
}

survival_output = {
    "holding_days": 5,
    "prob_hit_target": 0.65
}
```

#### Step 2: Entry Conditions
```python
def should_enter_trade(predictions, technical_indicators):
    """
    Entry conditions (ALL must be true)
    """
    # 1. Strong signal with high confidence
    if predictions["signal"] != "BUY":
        return False
    
    if predictions["confidence"] < 0.55:  # Minimum 55% confidence
        return False
    
    # 2. Positive expected return
    if predictions["expected_return"] < 0.015:  # Minimum 1.5% expected
        return False
    
    # 3. Acceptable downside risk
    if predictions["q05"] < -0.05:  # Max 5% downside at Q05
        return False
    
    # 4. Technical confirmation
    if not technical_indicators["trend_bullish"]:
        return False
    
    # 5. Probability of success
    if predictions["prob_hit_target"] < 0.50:  # At least 50% chance
        return False
    
    return True
```

### Entry Price Calculation

#### Method 1: Current Market Price
```python
entry_price = current_close_price
```

#### Method 2: Limit Order (Better Entry)
```python
# Enter on pullback to support
entry_price = current_close_price * 0.995  # 0.5% below current
```

#### Method 3: Breakout Entry
```python
# Enter on breakout above resistance
entry_price = resistance_level * 1.001  # 0.1% above resistance
```

### Entry Timing

#### Best Times to Enter
1. **Market Open** (9:30-10:00 AM): High liquidity
2. **Mid-Day** (12:00-2:00 PM): Reduced volatility
3. **Last Hour** (3:00-4:00 PM): Momentum continuation

#### Avoid Entering
- During earnings announcements
- Major economic data releases
- Low volume periods
- Extreme volatility (ATR > 2x average)

---

## 🎯 Exit Strategy

### Target Price Calculation

#### Method 1: Quantile-Based (Primary)
```python
target_price = entry_price * (1 + q50_return)

# Example:
# Entry: $100
# Q50 return: 0.0236 (2.36%)
# Target: $100 * 1.0236 = $102.36
```

#### Method 2: Risk-Reward Based
```python
risk = entry_price - stop_loss
reward = risk * risk_reward_ratio

target_price = entry_price + reward

# Example:
# Entry: $100
# Stop: $95 (risk = $5)
# RR Ratio: 2:1
# Target: $100 + ($5 * 2) = $110
```

#### Method 3: Technical Levels
```python
# Use resistance levels
target_price = next_resistance_level

# Or Fibonacci extensions
target_price = entry_price + (entry_price - swing_low) * 1.618
```

### Stop-Loss Calculation

#### Method 1: ATR-Based (Primary)
```python
stop_loss = entry_price - (ATR_14 * multiplier)

# Conservative: multiplier = 2.0
# Moderate: multiplier = 1.5
# Aggressive: multiplier = 1.0

# Example:
# Entry: $100
# ATR: $2.50
# Multiplier: 2.0
# Stop: $100 - ($2.50 * 2) = $95
```

**Why ATR?**
- Adapts to volatility
- Wider stops in volatile markets
- Tighter stops in calm markets

#### Method 2: Quantile-Based
```python
stop_loss = entry_price * (1 + q05_return)

# Example:
# Entry: $100
# Q05: -0.02 (-2%)
# Stop: $100 * 0.98 = $98
```

**Advantage:** Based on actual predicted downside

#### Method 3: Technical Levels
```python
# Below recent swing low
stop_loss = recent_swing_low * 0.995

# Below support level
stop_loss = support_level * 0.99
```

#### Method 4: Fixed Percentage
```python
stop_loss = entry_price * (1 - stop_pct)

# Conservative: 2%
# Moderate: 3%
# Aggressive: 5%
```

### Trailing Stop

#### Implementation
```python
def update_trailing_stop(current_price, entry_price, stop_loss, trailing_pct=0.02):
    """
    Move stop-loss up as price increases
    """
    # Calculate potential new stop
    new_stop = current_price * (1 - trailing_pct)
    
    # Only move stop up, never down
    if new_stop > stop_loss:
        stop_loss = new_stop
    
    return stop_loss

# Example:
# Entry: $100, Initial Stop: $95
# Price moves to $110
# New Stop: $110 * 0.98 = $107.80 (locked in $7.80 profit)
```

### Time-Based Exit

#### Maximum Holding Period
```python
max_holding_days = survival_model["suggested_holding_period_days"] * 1.5

# If target not hit within max_holding_days, exit
if days_held > max_holding_days:
    exit_trade()
```

#### Optimal Exit Time
```python
# Exit when probability of further gains drops
if days_held >= median_days_to_target:
    if current_profit > 0:
        exit_trade()  # Take profits
```

---

## 🛡️ Risk Management

### Risk Per Trade

#### Formula
```python
risk_per_trade = portfolio_value * risk_percentage

# Conservative: 1%
# Moderate: 2%
# Aggressive: 3%

# Example:
# Portfolio: $10,000
# Risk: 2%
# Risk per trade: $200
```

### Position Sizing

#### Method 1: Fixed Risk (Primary)
```python
position_size = risk_per_trade / (entry_price - stop_loss)

# Example:
# Risk per trade: $200
# Entry: $100
# Stop: $95
# Risk per share: $5
# Position size: $200 / $5 = 40 shares
```

#### Method 2: Kelly Criterion
```python
kelly_fraction = (win_rate * avg_win - (1 - win_rate) * avg_loss) / avg_win

position_size = portfolio_value * kelly_fraction / entry_price

# Example:
# Win rate: 60%
# Avg win: 5%
# Avg loss: 3%
# Kelly: (0.6 * 0.05 - 0.4 * 0.03) / 0.05 = 0.36 (36%)
# Use half-Kelly: 18%
```

#### Method 3: Volatility-Adjusted
```python
base_position = portfolio_value * 0.10  # 10% base
volatility_adj = 1 / (ATR / price)  # Inverse volatility

position_size = base_position * volatility_adj / entry_price
```

### Portfolio Risk Limits

#### Maximum Exposure
```python
# Never risk more than 6% of portfolio across all trades
total_risk = sum(position_risk for all open positions)

if total_risk > portfolio_value * 0.06:
    reject_new_trade()
```

#### Maximum Positions
```python
# Limit number of concurrent positions
max_positions = 5  # For $10k portfolio
max_positions = 10  # For $50k portfolio
max_positions = 20  # For $100k+ portfolio
```

#### Correlation Limits
```python
# Avoid highly correlated positions
if correlation(new_stock, existing_positions) > 0.7:
    reduce_position_size()
```

---

## 💰 Position Sizing

### Complete Position Sizing Formula

```python
def calculate_position_size(
    portfolio_value: float,
    entry_price: float,
    stop_loss: float,
    risk_percentage: float = 0.02,
    confidence: float = 0.65,
    max_position_pct: float = 0.20
):
    """
    Calculate optimal position size
    
    Args:
        portfolio_value: Total portfolio value
        entry_price: Entry price per share
        stop_loss: Stop-loss price per share
        risk_percentage: % of portfolio to risk (default 2%)
        confidence: Model confidence (0-1)
        max_position_pct: Max % of portfolio in single position
    
    Returns:
        Number of shares to buy
    """
    # 1. Calculate risk per trade
    risk_amount = portfolio_value * risk_percentage
    
    # 2. Calculate risk per share
    risk_per_share = entry_price - stop_loss
    
    # 3. Base position size
    base_shares = risk_amount / risk_per_share
    
    # 4. Adjust for confidence
    confidence_adj = 0.5 + (confidence - 0.5) * 1.5  # Scale confidence
    adjusted_shares = base_shares * confidence_adj
    
    # 5. Apply maximum position limit
    max_shares = (portfolio_value * max_position_pct) / entry_price
    final_shares = min(adjusted_shares, max_shares)
    
    # 6. Round to whole shares
    final_shares = int(final_shares)
    
    return final_shares

# Example:
shares = calculate_position_size(
    portfolio_value=10000,
    entry_price=100,
    stop_loss=95,
    risk_percentage=0.02,
    confidence=0.65,
    max_position_pct=0.20
)
# Result: 40 shares
```

### Position Sizing Examples

#### Example 1: Conservative
```
Portfolio: $10,000
Risk: 1%
Entry: $50
Stop: $48
Risk per share: $2
Position: ($10,000 * 0.01) / $2 = 50 shares
Investment: $2,500 (25% of portfolio)
```

#### Example 2: Moderate
```
Portfolio: $10,000
Risk: 2%
Entry: $100
Stop: $95
Risk per share: $5
Position: ($10,000 * 0.02) / $5 = 40 shares
Investment: $4,000 (40% of portfolio)
```

#### Example 3: Aggressive
```
Portfolio: $10,000
Risk: 3%
Entry: $25
Stop: $23.50
Risk per share: $1.50
Position: ($10,000 * 0.03) / $1.50 = 200 shares
Investment: $5,000 (50% of portfolio)
```

---

## 📐 Complete Formulas

### Entry/Exit Calculations

#### 1. Expected Return
```
Expected Return = Σ (Probability_i × Return_i)

For 3 scenarios:
E[R] = P(BUY) × R_bullish + P(HOLD) × R_neutral + P(SELL) × R_bearish

Example:
E[R] = 0.65 × 0.05 + 0.30 × 0.01 + 0.05 × (-0.03)
     = 0.0325 + 0.003 - 0.0015
     = 0.034 (3.4%)
```

#### 2. Risk-Reward Ratio
```
RR Ratio = (Target - Entry) / (Entry - Stop)

Example:
Entry: $100
Target: $110
Stop: $95
RR = ($110 - $100) / ($100 - $95) = $10 / $5 = 2:1
```

#### 3. Win Rate Needed
```
Win Rate Needed = 1 / (1 + RR Ratio)

Example:
RR = 2:1
Win Rate = 1 / (1 + 2) = 0.333 (33.3%)

Interpretation: Need to win 33.3% of trades to break even
```

#### 4. Expected Value
```
EV = (Win Rate × Avg Win) - (Loss Rate × Avg Loss)

Example:
Win Rate: 60%
Avg Win: $500
Loss Rate: 40%
Avg Loss: $200
EV = (0.60 × $500) - (0.40 × $200) = $300 - $80 = $220 per trade
```

### Probability Calculations

#### 5. Probability of No Loss
```
P(No Loss) = P(Return ≥ 0)

Using quantile model:
If Q05 ≥ 0: P(No Loss) ≈ 0.95
If Q05 < 0: P(No Loss) = 1 - CDF(0)

Approximation:
P(No Loss) = 1 - |Q05| / (|Q05| + 0.05)

Example:
Q05 = -0.02
P(No Loss) = 1 - 0.02 / (0.02 + 0.05) = 1 - 0.286 = 0.714 (71.4%)
```

#### 6. Probability of Hitting Target
```
P(Hit Target) = f(Q50, Q95, Confidence)

Heuristic formula:
P(Hit Target) = min(0.95, 0.3 + Q50 × 8 + (Q95 - Q05) × adjustment)

Example:
Q50 = 0.018
Q95 = 0.04
Q05 = -0.02
P(Hit Target) = 0.3 + 0.018 × 8 = 0.444 (44.4%)
```

### Risk Metrics

#### 7. Maximum Drawdown
```
MDD = (Trough Value - Peak Value) / Peak Value

Example:
Peak: $12,000
Trough: $9,000
MDD = ($9,000 - $12,000) / $12,000 = -0.25 (-25%)
```

#### 8. Sharpe Ratio
```
Sharpe = (Portfolio Return - Risk-Free Rate) / Portfolio Std Dev

Example:
Portfolio Return: 15%
Risk-Free Rate: 3%
Std Dev: 20%
Sharpe = (0.15 - 0.03) / 0.20 = 0.60
```

#### 9. Sortino Ratio
```
Sortino = (Portfolio Return - Risk-Free Rate) / Downside Deviation

Only considers downside volatility (better than Sharpe)
```

#### 10. Calmar Ratio
```
Calmar = Annual Return / Maximum Drawdown

Example:
Annual Return: 20%
Max Drawdown: 15%
Calmar = 0.20 / 0.15 = 1.33
```

---

## 🎯 Complete Trading Workflow

### Step-by-Step Process

```python
# 1. Get predictions
predictions = predict_for_symbol("AAPL")

# 2. Check entry conditions
if should_enter_trade(predictions, technical_indicators):
    
    # 3. Calculate entry price
    entry_price = current_price
    
    # 4. Calculate stop-loss
    stop_loss = entry_price - (ATR * 2)
    
    # 5. Calculate target
    target_price = entry_price * (1 + predictions["q50"])
    
    # 6. Calculate position size
    shares = calculate_position_size(
        portfolio_value=10000,
        entry_price=entry_price,
        stop_loss=stop_loss,
        risk_percentage=0.02,
        confidence=predictions["confidence"]
    )
    
    # 7. Verify risk-reward
    rr_ratio = (target_price - entry_price) / (entry_price - stop_loss)
    if rr_ratio < 1.5:
        reject_trade()  # RR too low
    
    # 8. Execute trade
    place_order(
        symbol="AAPL",
        side="BUY",
        quantity=shares,
        price=entry_price,
        stop_loss=stop_loss,
        target=target_price
    )
    
    # 9. Monitor position
    while position_open:
        current_price = get_current_price()
        
        # Update trailing stop
        stop_loss = update_trailing_stop(current_price, entry_price, stop_loss)
        
        # Check exit conditions
        if current_price >= target_price:
            exit_trade("TARGET_HIT")
        elif current_price <= stop_loss:
            exit_trade("STOP_LOSS")
        elif days_held > max_holding_days:
            exit_trade("TIME_LIMIT")
```

---

## 📊 Performance Tracking

### Key Metrics to Track

```python
metrics = {
    "total_trades": 100,
    "winning_trades": 62,
    "losing_trades": 38,
    "win_rate": 0.62,
    "avg_win": 0.045,  # 4.5%
    "avg_loss": -0.025,  # -2.5%
    "avg_rr_ratio": 1.8,
    "expectancy": 0.0189,  # 1.89% per trade
    "sharpe_ratio": 1.25,
    "max_drawdown": -0.18,  # -18%
    "profit_factor": 1.76,  # Gross profit / Gross loss
    "avg_holding_days": 5.2
}
```

---

## 🎯 Conclusion

The trading strategy combines:
1. **AI Predictions**: High-confidence signals
2. **Risk Management**: Fixed risk per trade
3. **Position Sizing**: Optimal capital allocation
4. **Exit Strategy**: Multiple exit methods
5. **Performance Tracking**: Continuous improvement

**Key Principle:** Protect capital first, profits second.

**Remember:** No strategy wins 100% of the time. The goal is positive expectancy over many trades.
