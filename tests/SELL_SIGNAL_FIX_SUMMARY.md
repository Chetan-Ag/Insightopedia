# SELL Signal Issue - Root Cause Analysis

## Problem
SELL probability is always 0% because the training data has NO SELL labels.

## Root Cause Found

### Raw Data Analysis
- AAPL raw data HAS 30.2% SELL cases (returns <= -2%)
- Min return: -58.76%
- Returns < -2%: 3,428 samples (30.2%)

### After Processing
- SELL labels: 0 (0.0%)
- Min return: -0.09%
- Returns < -2%: 0 samples (0.0%)

## Why SELL Labels Are Lost

The issue is in the data pipeline order:

1. `fetch_stock()` - Gets raw data ✓
2. `build_features()` - Adds indicators, calls `dropna()` ✓
3. `build_labels()` - Adds future returns ✓
4. Final `dropna()` in `build_labels()` - **Removes last 21 rows** ✗

The problem: `dropna()` removes rows where future returns are NaN (last 21 rows), but these rows contain historical data with NEGATIVE returns that should be SELL labels.

## The Real Issue

When `build_features()` is called BEFORE labels are added, it doesn't know about future returns. Then when labels are added, the `dropna()` at the end removes rows, but by then the damage is done - the feature builder already processed the data.

## Solution

The fix requires changing the pipeline order in `fix_and_retrain.py`:

```python
# CURRENT (WRONG)
df = fetch_stock(symbol)
df = build_features(df, symbol=symbol)  # dropna() here loses data
df = build_labels(df)  # Too late, data already lost

# CORRECT
df = fetch_stock(symbol)
df = build_labels(df)  # Add labels FIRST (keeps all data)
df = build_features(df, symbol=symbol, drop_na_final=False)  # Then features
df = df.dropna()  # Final cleanup
```

## Quick Fix Applied

1. Removed forward-fill in `add_future_returns()` that was corrupting negative returns
2. Added `is_unbalance=True` to LightGBM classifier
3. Added class distribution logging

## What Still Needs Fixing

The pipeline order in training scripts needs to be corrected so labels are added BEFORE feature building, not after.

## Expected Result After Fix

- SELL labels: ~30% of data
- BUY labels: ~37% of data  
- HOLD labels: ~33% of data
- Model will learn to predict SELL signals properly
