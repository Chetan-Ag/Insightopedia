# Signal Classification Test Report

## Executive Summary

**Test Date:** 2025-12-07  
**Status:** ❌ **ISSUES FOUND**  
**Severity:** HIGH - Boundary condition logic error

---

## Problem Identified

The current signal classification logic in `src/labels/label_builder.py` has **incorrect boundary handling** that causes misclassification at threshold values.

### Current Implementation (INCORRECT)

```python
def add_signal_labels(df: pd.DataFrame, buy_threshold: float = 0.02, sell_threshold: float = -0.02):
    df["Signal_Label"] = pd.cut(
        df["Future_5D_Return"],
        bins=[-999, sell_threshold, buy_threshold, 999],
        labels=["SELL", "HOLD", "BUY"]
    )
    return df
```

### Issue Details

`pd.cut()` with default `right=True` creates intervals:
- **SELL**: (-999, -0.02]  ← includes -0.02 ✓
- **HOLD**: (-0.02, 0.02]  ← includes 0.02 ❌
- **BUY**: (0.02, 999]

This causes:
- ✓ Value = -2.0% correctly classified as SELL
- ❌ Value = +2.0% incorrectly classified as HOLD (should be BUY)

---

## Test Results

### Failed Test Cases

| Future Return | Expected | Actual | Status |
|--------------|----------|--------|--------|
| +2.0% | BUY | HOLD | ❌ FAIL |
| -2.0% | SELL | SELL | ✓ PASS |

### Passing Test Cases

| Future Return | Expected | Actual | Status |
|--------------|----------|--------|--------|
| +5.0% | BUY | BUY | ✓ PASS |
| +3.0% | BUY | BUY | ✓ PASS |
| +1.5% | HOLD | HOLD | ✓ PASS |
| 0.0% | HOLD | HOLD | ✓ PASS |
| -1.5% | HOLD | HOLD | ✓ PASS |
| -3.0% | SELL | SELL | ✓ PASS |

---

## Impact Analysis

### Business Impact
- **Misclassified BUY signals**: Stocks with exactly 2% expected return are classified as HOLD instead of BUY
- **Trading decisions**: Potentially missing profitable trades at the threshold
- **Model performance**: Incorrect labels during training affect model accuracy

### Technical Impact
- Affects all models trained with these labels
- Historical predictions may be inconsistent
- Backtesting results may be inaccurate

---

## Recommended Solutions

### Solution 1: np.select() (RECOMMENDED) ✓

```python
def add_signal_labels(df: pd.DataFrame, buy_threshold: float = 0.02, sell_threshold: float = -0.02):
    conditions = [
        df["Future_5D_Return"] >= buy_threshold,
        df["Future_5D_Return"] <= sell_threshold
    ]
    choices = ["BUY", "SELL"]
    df["Signal_Label"] = np.select(conditions, choices, default="HOLD")
    return df
```

**Advantages:**
- ✓ Explicit and readable logic
- ✓ Clear boundary handling: >= buy_threshold → BUY, <= sell_threshold → SELL
- ✓ No ambiguity with intervals
- ✓ Easy to maintain and debug
- ✓ All tests pass

**Test Results:** 8/8 PASS

---

### Solution 2: Manual if-else (ALTERNATIVE) ✓

```python
def add_signal_labels(df: pd.DataFrame, buy_threshold: float = 0.02, sell_threshold: float = -0.02):
    def classify_signal(return_val):
        if return_val >= buy_threshold:
            return "BUY"
        elif return_val <= sell_threshold:
            return "SELL"
        else:
            return "HOLD"
    
    df["Signal_Label"] = df["Future_5D_Return"].apply(classify_signal)
    return df
```

**Advantages:**
- ✓ Very explicit
- ✓ Easy to understand
- ✓ All tests pass

**Disadvantages:**
- Slower than vectorized operations for large datasets

**Test Results:** 8/8 PASS

---

### Solution 3: Adjusted bins (NOT RECOMMENDED) ❌

```python
epsilon = 1e-10
df["Signal_Label"] = pd.cut(
    df["Future_5D_Return"],
    bins=[-999, sell_threshold - epsilon, buy_threshold - epsilon, 999],
    labels=["SELL", "HOLD", "BUY"]
)
```

**Test Results:** 7/8 PASS (still fails at -2.0%)

---

## Recommended Action Plan

### Immediate Actions

1. **Update `src/labels/label_builder.py`**
   - Replace `pd.cut()` with `np.select()` approach
   - Add unit tests for boundary conditions

2. **Retrain Models**
   - Regenerate labels with corrected logic
   - Retrain all classification models
   - Update model versions

3. **Validate Historical Data**
   - Check how many records are affected
   - Assess impact on existing predictions

### Code Change Required

**File:** `src/labels/label_builder.py`  
**Function:** `add_signal_labels()`  
**Lines:** ~25-30

```python
# BEFORE (INCORRECT)
df["Signal_Label"] = pd.cut(
    df["Future_5D_Return"],
    bins=[-999, sell_threshold, buy_threshold, 999],
    labels=["SELL", "HOLD", "BUY"]
)

# AFTER (CORRECT)
conditions = [
    df["Future_5D_Return"] >= buy_threshold,
    df["Future_5D_Return"] <= sell_threshold
]
choices = ["BUY", "SELL"]
df["Signal_Label"] = np.select(conditions, choices, default="HOLD")
```

---

## Test Coverage

### Test Files Created
1. `tests/test_signal_classification.py` - Initial boundary test
2. `tests/test_signal_detailed_analysis.py` - pd.cut() behavior analysis
3. `tests/test_signal_final_solution.py` - Solution comparison

### Test Scenarios Covered
- ✓ Positive returns above threshold
- ✓ Positive returns below threshold
- ✓ Negative returns above threshold
- ✓ Negative returns below threshold
- ✓ Exact boundary values (+2%, -2%)
- ✓ Zero return
- ✓ Extreme values

---

## Conclusion

The signal classification logic has a **critical boundary condition bug** that misclassifies returns at exactly the buy threshold. The recommended fix using `np.select()` resolves this issue and provides clearer, more maintainable code.

**Priority:** HIGH  
**Effort:** LOW (simple code change)  
**Risk:** MEDIUM (requires model retraining)

---

## Appendix: Test Execution

```bash
# Run all signal classification tests
python tests/test_signal_classification.py
python tests/test_signal_detailed_analysis.py
python tests/test_signal_final_solution.py
```

**All tests available in:** `tests/` directory
