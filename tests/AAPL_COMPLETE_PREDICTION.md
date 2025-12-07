# AAPL Complete Prediction Breakdown

**Generated**: December 6, 2025  
**As Of**: December 5, 2025

---

## Core Prediction

| Field | Value | Description |
|-------|-------|-------------|
| **symbol** | AAPL | Apple Inc. |
| **signal** | **BUY** | Trading recommendation |
| **confidence** | **65.5%** | Model confidence in BUY signal |
| **entry** | **$278.78** | Recommended entry price |
| **target** | **$285.46** | Target price (take profit) |
| **stop** | **$273.20** | Stop loss price |
| **pct** | **+2.40%** | Expected return percentage |
| **prob_no_loss** | **77.9%** | Probability of not losing money |
| **prob_hit_target** | **54.7%** | Probability of hitting target |
| **holding_days** | **5** | Recommended holding period |

---

## Future Price Series (Quantile Predictions)

### 1-Day Forecast
| Quantile | Price | Return | Interpretation |
|----------|-------|--------|----------------|
| **q05** (5th percentile) | $279.19 | +0.15% | Worst-case scenario (95% confidence above this) |
| **q50** (median) | $285.46 | +2.40% | Most likely outcome |
| **q95** (95th percentile) | $299.39 | +7.39% | Best-case scenario (5% chance above this) |

### 5-Day Forecast
| Quantile | Price | Return | Interpretation |
|----------|-------|--------|----------------|
| **q05** (5th percentile) | $284.77 | +2.15% | Worst-case after 5 days |
| **q50** (median) | $291.17 | +4.44% | Expected price after 5 days |
| **q95** (95th percentile) | $305.38 | +9.54% | Best-case after 5 days |

---

## Possible Stop Losses

| Price | Method | Confidence | Risk | Description |
|-------|--------|------------|------|-------------|
| **$273.20** | q05 | 85% | -2.00% | Based on 5th percentile quantile (conservative) |
| **$270.42** | atr | 60% | -3.00% | Based on ATR (Average True Range) volatility |

**Recommendation**: Use $273.20 stop loss (higher confidence, tighter stop)

---

## Holding Period Analysis

| Metric | Value | Description |
|--------|-------|-------------|
| **suggested_holding_period_days** | **5 days** | Optimal holding period |
| **median_days_to_target** | **5 days** | Expected time to reach target |
| **median_days_to_stop** | **3 days** | Expected time to hit stop if trade fails |
| **policy** | default | Risk management policy used |
| **method** | empirical_fallback | Calculation method |
| **confidence** | 50% | Confidence in holding period estimate |

### Probability of Hitting Target Within Days

| Days | Probability | Interpretation |
|------|-------------|----------------|
| **3 days** | 30% | Low chance of quick profit |
| **5 days** | 50% | 50/50 chance at recommended holding period |
| **7 days** | 65% | Better odds if you hold longer |

**Insight**: Patience pays - probability increases from 30% (3 days) to 65% (7 days)

---

## Risk-Reward Analysis

### Trade Setup
```
Entry:  $278.78
Target: $285.46 (+2.40% / +$6.68)
Stop:   $273.20 (-2.00% / -$5.58)

Risk-Reward Ratio: 1.20:1
```

### Probability Analysis
```
Probability of Profit: 77.9%
Probability of Loss:   22.1%
Probability Hit Target: 54.7%

Expected Value: Positive (favorable odds)
```

### Position Sizing Example (for $10,000 portfolio)
```
Risk per trade: 2% of portfolio = $200
Position size: $200 / $5.58 = 35.8 shares
Investment: 35.8 × $278.78 = $9,980

If Target Hit: +$239 profit (+2.40%)
If Stop Hit:   -$200 loss (-2.00%)
```

---

## Model Metadata

### Models Used
| Model Type | Version | Pipeline |
|------------|---------|----------|
| **Classification** | 20251205T172627Z | lgbm_classification |
| **Regression** | 20251205T172627Z | lgbm_regression |
| **Quantile q05** | 20251205T172627Z | lgbm_quantile |
| **Quantile q50** | 20251205T172627Z | lgbm_quantile |
| **Quantile q95** | 20251205T172627Z | lgbm_quantile |
| **Survival** | 20251205T172627Z | lgbm_survival |

### Features Used (44 total)
**Price Features**: Close, Open, High, Low, Volume, Adj Close_AAPL

**Momentum Indicators**: RSI_14, MACD, MACD_Signal, MACD_Hist, ROC_10, Williams_R_14

**Trend Indicators**: SMA_20, EMA_20, Close_EMA20, Close_to_EMA20, ADX_14

**Volatility Indicators**: ATR_14, Bollinger Bands (BB_Lower, BB_Middle, BB_Upper), Keltner Channels (KC_Lower, KC_Middle, KC_Upper), Volatility_21D, Volatility_5D

**Volume Indicators**: OBV, CMF_20, MFI_14, VWAP

**Price Patterns**: Price_Rel_High_21, Price_Rel_Low_21, Rolling_Max_Drawdown_21

**Returns**: Return_1D, Return_5D, Return_10D, Lag1_Return, Lag2_Return, Lag3_Return, LogReturn

**Time Features**: day_of_week, dow_cos, dow_sin

**Statistical**: Z_Score_20

**Feature Hash**: 4087ee235dae0e27e4f93547283e5b43

---

## Trading Decision Summary

### ✅ Reasons to BUY:
1. **Positive Signal**: 65.5% confidence BUY
2. **High Safety**: 77.9% probability of not losing money
3. **Positive Quantiles**: Even worst-case (q05) shows +0.15% gain
4. **Favorable Risk-Reward**: 1.20:1 ratio
5. **Expected Return**: +2.40% in 5 days

### ⚠️ Considerations:
1. **Moderate Confidence**: 65.5% is not extremely high
2. **Target Probability**: Only 54.7% chance of hitting target
3. **Time Sensitive**: Best odds after 7 days (65%), not 5 days (50%)
4. **Modest Return**: 2.40% is conservative

### 📊 Final Recommendation:
**BUY with caution**
- Enter at: $278.78
- Target: $285.46
- Stop: $273.20
- Hold for: 5-7 days
- Position size: Risk no more than 2% of portfolio

---

**Disclaimer**: This is a model prediction based on historical data and technical indicators. Past performance does not guarantee future results. Always do your own research and consider your risk tolerance before trading.
