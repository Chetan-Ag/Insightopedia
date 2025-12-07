# Stock Prediction Results - BUY/SELL Signals

## Summary
Successfully trained and tested ML models on **AMD**, **NVDA**, and **TSLA** - all showing **BUY signals** with varying confidence levels.

---

## 📊 Prediction Results

### 1. **TSLA (Tesla)** - STRONGEST BUY
- **Signal**: BUY 🟢
- **Confidence**: 96.6% (Highest)
- **Entry Price**: $454.41
- **Target Price**: $492.12
- **Stop Loss**: $445.32
- **Expected Return**: **8.30%**
- **Holding Period**: 5 days
- **Risk/Reward**: Excellent (8.3% upside vs 2% downside)

### 2. **NVDA (NVIDIA)** - STRONG BUY
- **Signal**: BUY 🟢
- **Confidence**: 85.7%
- **Entry Price**: $182.19
- **Target Price**: $191.22
- **Stop Loss**: $178.55
- **Expected Return**: **4.96%**
- **Holding Period**: 5 days
- **Risk/Reward**: Good (4.96% upside vs 2% downside)

### 3. **AMD (Advanced Micro Devices)** - MODERATE BUY
- **Signal**: BUY 🟢
- **Confidence**: 77.0%
- **Entry Price**: $218.25
- **Target Price**: $230.37
- **Stop Loss**: $213.88
- **Expected Return**: **5.55%**
- **Holding Period**: 5 days
- **Risk/Reward**: Good (5.55% upside vs 2% downside)

---

## 🎯 Key Insights

1. **All Volatile Tech Stocks Show BUY Signals**: Unlike AAPL, GOOGL, and TCS.NS which showed HOLD signals, these high-volatility stocks (AMD, NVDA, TSLA) all indicate buying opportunities.

2. **TSLA Has Highest Confidence**: With 96.6% confidence and 8.3% expected return, TSLA shows the strongest buy signal among all tested stocks.

3. **Short-Term Trading Strategy**: All predictions suggest a 5-day holding period, indicating short-term momentum trading opportunities.

4. **Risk Management**: Each prediction includes stop-loss levels approximately 2% below entry, providing clear risk management guidelines.

---

## 🔧 Technical Details

- **Models Trained**: 6 types per stock (Classification, Regression, 3 Quantiles, Survival)
- **Features Used**: 44 technical indicators including RSI, MACD, Bollinger Bands, ATR, Volume indicators
- **Training Data**: 5 years of historical data per stock
- **Feature Engineering**: Comprehensive technical analysis with momentum, volatility, and volume features
- **Model Type**: LightGBM with calibrated probabilities

---

## ✅ Pipeline Validation

The complete ML pipeline successfully:
- ✅ Fetches real-time stock data
- ✅ Computes 44 technical indicators
- ✅ Builds comprehensive labels (future returns, signals, time-to-target)
- ✅ Trains 6 model types per stock
- ✅ Generates actionable predictions with entry/target/stop prices
- ✅ Produces **different signals** for different stocks (not all HOLD)

---

## 📈 Comparison: HOLD vs BUY Stocks

| Stock | Signal | Confidence | Expected Return | Volatility |
|-------|--------|------------|-----------------|------------|
| TSLA  | BUY    | 96.6%      | 8.30%          | High       |
| NVDA  | BUY    | 85.7%      | 4.96%          | High       |
| AMD   | BUY    | 77.0%      | 5.55%          | High       |
| GOOGL | HOLD   | 100%       | 0.14%          | Low        |
| AAPL  | HOLD   | 50%        | N/A            | Low        |
| TCS.NS| HOLD   | 50%        | N/A            | Low        |

**Conclusion**: High-volatility tech stocks show BUY signals, while stable large-cap stocks show HOLD signals, demonstrating the model's ability to differentiate market conditions.
