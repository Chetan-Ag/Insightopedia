# Technical Indicators - Complete Reference

## 📊 Overview

Insightopedia computes **44 technical features** from raw OHLCV data. These indicators capture trend, momentum, volatility, and volume characteristics.

---

## 📈 Trend Indicators

### 1. Simple Moving Average (SMA)
**Formula:**
```
SMA(n) = (P₁ + P₂ + ... + Pₙ) / n
```

**Implementation:**
```python
df['SMA_20'] = df['Close'].rolling(window=20).mean()
```

**Purpose:** Identifies trend direction and support/resistance levels

**Parameters:**
- Window: 20 periods (default)

**Interpretation:**
- Price > SMA → Uptrend
- Price < SMA → Downtrend

---

### 2. Exponential Moving Average (EMA)
**Formula:**
```
EMA(t) = Price(t) × α + EMA(t-1) × (1 - α)
where α = 2 / (n + 1)
```

**Implementation:**
```python
df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
```

**Purpose:** More responsive to recent price changes than SMA

**Parameters:**
- Span: 20 periods (default)

**Advantages:**
- Reacts faster to price changes
- Reduces lag compared to SMA

---

## 🚀 Momentum Indicators

### 3. Relative Strength Index (RSI)
**Formula:**
```
RS = Average Gain / Average Loss
RSI = 100 - (100 / (1 + RS))
```

**Implementation:**
```python
delta = df['Close'].diff()
gain = delta.where(delta > 0, 0).ewm(span=14).mean()
loss = -delta.where(delta < 0, 0).ewm(span=14).mean()
rs = gain / loss
df['RSI_14'] = 100 - (100 / (1 + rs))
```

**Purpose:** Identifies overbought/oversold conditions

**Parameters:**
- Period: 14 (default)

**Interpretation:**
- RSI > 70 → Overbought (potential sell)
- RSI < 30 → Oversold (potential buy)
- RSI = 50 → Neutral

**Trading Signals:**
- Divergence: Price makes new high but RSI doesn't → Bearish
- Divergence: Price makes new low but RSI doesn't → Bullish

---

### 4. Moving Average Convergence Divergence (MACD)
**Formula:**
```
MACD Line = EMA(12) - EMA(26)
Signal Line = EMA(9) of MACD Line
Histogram = MACD Line - Signal Line
```

**Implementation:**
```python
ema_fast = df['Close'].ewm(span=12).mean()
ema_slow = df['Close'].ewm(span=26).mean()
df['MACD'] = ema_fast - ema_slow
df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
```

**Purpose:** Trend following and momentum indicator

**Parameters:**
- Fast EMA: 12
- Slow EMA: 26
- Signal EMA: 9

**Interpretation:**
- MACD > Signal → Bullish
- MACD < Signal → Bearish
- Histogram expanding → Trend strengthening
- Histogram contracting → Trend weakening

---

### 5. Rate of Change (ROC)
**Formula:**
```
ROC = ((Price(t) - Price(t-n)) / Price(t-n)) × 100
```

**Implementation:**
```python
df['ROC_10'] = ((df['Close'] - df['Close'].shift(10)) / 
                 df['Close'].shift(10)) * 100
```

**Purpose:** Measures momentum as percentage change

**Parameters:**
- Period: 10 (default)

**Interpretation:**
- ROC > 0 → Upward momentum
- ROC < 0 → Downward momentum
- Extreme values → Potential reversal

---

## 📉 Volatility Indicators

### 6. Bollinger Bands
**Formula:**
```
Middle Band = SMA(20)
Upper Band = SMA(20) + (2 × σ)
Lower Band = SMA(20) - (2 × σ)
where σ = Standard Deviation
```

**Implementation:**
```python
sma = df['Close'].rolling(window=20).mean()
std = df['Close'].rolling(window=20).std()
df['BB_Middle'] = sma
df['BB_Upper'] = sma + (std * 2)
df['BB_Lower'] = sma - (std * 2)
```

**Purpose:** Measures volatility and identifies overbought/oversold

**Parameters:**
- Period: 20
- Standard Deviations: 2

**Interpretation:**
- Price touching upper band → Overbought
- Price touching lower band → Oversold
- Bands widening → Increasing volatility
- Bands narrowing → Decreasing volatility (squeeze)

**Trading Strategy:**
- Bollinger Bounce: Buy at lower band, sell at upper band
- Bollinger Squeeze: Breakout after bands narrow

---

### 7. Average True Range (ATR)
**Formula:**
```
True Range = max(High - Low, |High - Close(prev)|, |Low - Close(prev)|)
ATR = EMA(True Range, n)
```

**Implementation:**
```python
high_low = df['High'] - df['Low']
high_close = abs(df['High'] - df['Close'].shift(1))
low_close = abs(df['Low'] - df['Close'].shift(1))
true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
df['ATR_14'] = true_range.rolling(window=14).mean()
```

**Purpose:** Measures market volatility

**Parameters:**
- Period: 14 (default)

**Usage:**
- Stop-loss placement: Entry ± (2 × ATR)
- Position sizing: Risk / ATR
- Volatility filter: Trade only when ATR > threshold

---

### 8. Donchian Channels
**Formula:**
```
Upper Channel = Highest High over n periods
Lower Channel = Lowest Low over n periods
Middle Channel = (Upper + Lower) / 2
```

**Implementation:**
```python
df['Donchian_Upper'] = df['High'].rolling(window=20).max()
df['Donchian_Lower'] = df['Low'].rolling(window=20).min()
df['Donchian_Middle'] = (df['Donchian_Upper'] + df['Donchian_Lower']) / 2
```

**Purpose:** Identifies breakouts and trend strength

**Parameters:**
- Period: 20 (default)

**Trading Strategy:**
- Breakout above upper channel → Buy signal
- Breakout below lower channel → Sell signal

---

## 📊 Volume Indicators

### 9. On-Balance Volume (OBV)
**Formula:**
```
If Close > Close(prev): OBV = OBV(prev) + Volume
If Close < Close(prev): OBV = OBV(prev) - Volume
If Close = Close(prev): OBV = OBV(prev)
```

**Implementation:**
```python
price_diff = df['Close'].diff()
obv_values = ((price_diff > 0).astype(int) * df['Volume'] - 
              (price_diff < 0).astype(int) * df['Volume'])
df['OBV'] = obv_values.cumsum()
```

**Purpose:** Relates volume to price changes

**Interpretation:**
- OBV rising + Price rising → Strong uptrend
- OBV falling + Price falling → Strong downtrend
- OBV diverging from price → Potential reversal

---

### 10. Money Flow Index (MFI)
**Formula:**
```
Typical Price = (High + Low + Close) / 3
Money Flow = Typical Price × Volume
Positive Flow = Sum of Money Flow when Typical Price increases
Negative Flow = Sum of Money Flow when Typical Price decreases
Money Ratio = Positive Flow / Negative Flow
MFI = 100 - (100 / (1 + Money Ratio))
```

**Implementation:**
```python
typical_price = (df['High'] + df['Low'] + df['Close']) / 3
money_flow = typical_price * df['Volume']
positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
positive_mf = positive_flow.rolling(window=14).sum()
negative_mf = negative_flow.rolling(window=14).sum()
money_ratio = positive_mf / negative_mf
df['MFI_14'] = 100 - (100 / (1 + money_ratio))
```

**Purpose:** Volume-weighted RSI

**Parameters:**
- Period: 14 (default)

**Interpretation:**
- MFI > 80 → Overbought
- MFI < 20 → Oversold
- Similar to RSI but considers volume

---

## 🎯 Trend Strength Indicators

### 11. Average Directional Index (ADX)
**Formula:**
```
+DM = High(t) - High(t-1) if positive, else 0
-DM = Low(t-1) - Low(t) if positive, else 0
+DI = 100 × EMA(+DM) / ATR
-DI = 100 × EMA(-DM) / ATR
DX = 100 × |+DI - -DI| / (+DI + -DI)
ADX = EMA(DX, n)
```

**Implementation:**
```python
# Simplified version in indicators.py
tr = max(High - Low, |High - Close(prev)|, |Low - Close(prev)|)
atr = EMA(tr, 14)
dm_plus = High - High(prev) if > Low(prev) - Low else 0
dm_minus = Low(prev) - Low if > High - High(prev) else 0
di_plus = 100 * EMA(dm_plus, 14) / atr
di_minus = 100 * EMA(dm_minus, 14) / atr
dx = 100 * |di_plus - di_minus| / (di_plus + di_minus)
df['ADX_14'] = EMA(dx, 14)
```

**Purpose:** Measures trend strength (not direction)

**Parameters:**
- Period: 14 (default)

**Interpretation:**
- ADX < 20 → Weak trend (range-bound)
- ADX 20-40 → Moderate trend
- ADX > 40 → Strong trend
- ADX > 50 → Very strong trend

**Note:** ADX doesn't indicate direction, only strength

---

## 🔢 Feature Summary

### Complete Feature List (44 features)

#### Price-Based (5)
1. Open
2. High
3. Low
4. Close
5. Volume

#### Trend Indicators (2)
6. SMA_20
7. EMA_20

#### Momentum Indicators (5)
8. RSI_14
9. MACD
10. MACD_Signal
11. MACD_Hist
12. ROC_10

#### Volatility Indicators (7)
13. BB_Middle
14. BB_Upper
15. BB_Lower
16. ATR_14
17. Donchian_Upper
18. Donchian_Lower
19. Donchian_Middle

#### Volume Indicators (2)
20. OBV
21. MFI_14

#### Trend Strength (1)
22. ADX_14

#### Derived Features (22)
23-44. Returns, ratios, lags, and engineered features

---

## 🎨 Feature Engineering Pipeline

```python
def compute_all_indicators(df):
    df = sma(df, 20)
    df = ema(df, 20)
    df = rsi(df, 14)
    df = macd(df)
    df = bollinger_bands(df, 20)
    df = atr(df, 14)
    df = obv(df)
    df = roc(df, 10)
    df = adx(df, 14)
    df = mfi(df, 14)
    df = donchian_channels(df, 20)
    return df
```

---

## 📊 Indicator Combinations

### Trend Confirmation
```
SMA_20 > EMA_20 AND MACD > MACD_Signal → Strong Uptrend
```

### Overbought/Oversold
```
RSI > 70 AND MFI > 80 → Extremely Overbought
RSI < 30 AND MFI < 20 → Extremely Oversold
```

### Volatility Breakout
```
ATR increasing AND Bollinger Bands widening → Volatility expansion
```

### Volume Confirmation
```
Price rising AND OBV rising → Confirmed uptrend
Price rising AND OBV falling → Weak uptrend (divergence)
```

---

## 🔧 Why These Indicators?

### Selection Criteria
1. **Proven Track Record**: Used by professional traders
2. **Complementary**: Cover different aspects (trend, momentum, volatility, volume)
3. **Computational Efficiency**: Fast to calculate
4. **ML-Friendly**: Provide numerical features for models
5. **Interpretability**: Easy to understand and explain

### Indicator Categories
- **Lagging Indicators**: SMA, EMA (confirm trends)
- **Leading Indicators**: RSI, MFI (predict reversals)
- **Volatility Measures**: ATR, Bollinger Bands (risk assessment)
- **Volume Indicators**: OBV, MFI (confirm price moves)

---

## 📈 Best Practices

### 1. Multiple Timeframes
- Use same indicators on different timeframes
- Align signals across timeframes

### 2. Confirmation
- Don't rely on single indicator
- Wait for 2-3 indicators to align

### 3. Context Matters
- Indicators behave differently in trending vs ranging markets
- Adjust parameters based on market conditions

### 4. Avoid Over-Optimization
- Don't curve-fit parameters to historical data
- Use standard parameters (14, 20, 50, 200)

---

## 🎯 Conclusion

These 44 features provide a comprehensive view of market dynamics, enabling the ML models to learn complex patterns and make accurate predictions.

**Key Takeaway:** No single indicator is perfect. The power comes from combining multiple indicators and letting ML models learn the optimal combinations.
