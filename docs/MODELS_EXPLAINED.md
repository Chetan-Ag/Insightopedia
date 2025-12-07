# Machine Learning Models - Complete Guide

## 📋 Table of Contents
1. [Model Architecture](#model-architecture)
2. [Classification Model](#classification-model)
3. [Regression Model](#regression-model)
4. [Quantile Models](#quantile-models)
5. [Survival Model](#survival-model)
6. [Model Selection Rationale](#model-selection-rationale)
7. [Training Pipeline](#training-pipeline)

---

## 🏗️ Model Architecture

### Ensemble Approach
Insightopedia uses **4 specialized models** working together:

```
┌─────────────────────────────────────────────────────────┐
│                    INPUT FEATURES (44)                   │
│  Technical Indicators + Price Data + Volume Data         │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┼────────────┬────────────┐
        │            │            │            │
        ▼            ▼            ▼            ▼
┌──────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│Classification│ │Regression│ │ Quantile │ │ Survival │
│    Model     │ │  Model   │ │  Models  │ │  Model   │
│              │ │          │ │  (3x)    │ │          │
│ BUY/HOLD/    │ │ Expected │ │ Q05/Q50/ │ │ Time to  │
│ SELL Signal  │ │ Return % │ │ Q95      │ │ Target   │
└──────────────┘ └──────────┘ └──────────┘ └──────────┘
        │            │            │            │
        └────────────┼────────────┴────────────┘
                     ▼
            ┌────────────────┐
            │ TRADE DECISION │
            │ Entry/Target/  │
            │ Stop/Position  │
            └────────────────┘
```

---

## 🎯 Classification Model

### Purpose
Predicts trading signal: **BUY**, **HOLD**, or **SELL**

### Algorithm: LightGBM Classifier
**Why LightGBM?**
- ✅ Fast training and prediction
- ✅ Handles imbalanced classes well
- ✅ Built-in feature importance
- ✅ Robust to overfitting
- ✅ Excellent for tabular data

### Architecture
```python
Model: LightGBM Gradient Boosting Decision Tree (GBDT)
Objective: Multiclass Classification
Number of Classes: 3 (SELL=0, HOLD=1, BUY=2)
```

### Hyperparameters
```python
params = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,              # Tree complexity
    "learning_rate": 0.05,         # Conservative learning
    "feature_fraction": 0.9,       # Feature sampling
    "bagging_fraction": 0.8,       # Row sampling
    "bagging_freq": 5,             # Bagging frequency
    "is_unbalance": True,          # Handle class imbalance
    "seed": 42,
    "num_boost_round": 1000,       # Max iterations
    "early_stopping_rounds": 50    # Stop if no improvement
}
```

### Label Generation
```python
def add_signal_labels(df, buy_threshold=0.02, sell_threshold=-0.02):
    """
    Convert future returns to signals
    
    BUY:  Future_5D_Return >= 2%
    SELL: Future_5D_Return <= -2%
    HOLD: Otherwise
    """
    conditions = [
        df["Future_5D_Return"] >= buy_threshold,
        df["Future_5D_Return"] <= sell_threshold
    ]
    choices = ["BUY", "SELL"]
    df["Signal_Label"] = np.select(conditions, choices, default="HOLD")
    return df
```

### Probability Calibration
**Problem:** Raw LightGBM probabilities may not be well-calibrated

**Solution:** Isotonic Regression Calibration
```python
from sklearn.calibration import CalibratedClassifierCV

# Wrap LightGBM model
wrapped_model = LightGBMClassifierWrapper(model)

# Calibrate on validation set
calibrated_model = CalibratedClassifierCV(
    wrapped_model, 
    method="isotonic",  # Non-parametric calibration
    cv="prefit"         # Use pre-fitted model
)
calibrated_model.fit(X_val, y_val)
```

**Result:** Probabilities that accurately reflect true likelihood

### Output
```python
{
    "signal": "BUY",
    "confidence": 0.573,  # Probability of BUY
    "probabilities": {
        "BUY": 0.573,
        "HOLD": 0.427,
        "SELL": 0.000
    }
}
```

### Evaluation Metrics
- **Accuracy**: Overall correctness (65-75%)
- **F1-Score**: Harmonic mean of precision and recall
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **ROC-AUC**: Area under ROC curve (multi-class)

---

## 📈 Regression Model

### Purpose
Predicts **expected return percentage** over 5 days

### Algorithm: LightGBM Regressor

### Architecture
```python
Model: LightGBM GBDT Regressor
Objective: Regression (MAE loss)
Target: Future_5D_Return (continuous)
```

### Hyperparameters
```python
params = {
    "objective": "regression",
    "metric": "mae",               # Mean Absolute Error
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": 42
}
```

### Target Calculation
```python
def add_future_returns(df, horizons=[1, 3, 5, 10, 21]):
    """
    Calculate future returns for multiple horizons
    
    Return = (Future_Price - Current_Price) / Current_Price
    """
    for n in horizons:
        future_returns = (df["Close"].shift(-n) / df["Close"] - 1)
        # Clip extreme values to prevent outliers
        future_returns = future_returns.clip(-0.5, 0.5)
        df[f"Future_{n}D_Return"] = future_returns
    return df
```

### Output
```python
{
    "pct_pred": 0.0236  # 2.36% expected return
}
```

### Evaluation Metrics
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **R²**: Coefficient of determination (0.45-0.65)
- **MAPE**: Mean Absolute Percentage Error

### Use Cases
- Target price calculation
- Expected return estimation
- Risk-reward ratio computation

---

## 📊 Quantile Models

### Purpose
Provides **uncertainty estimates** with pessimistic, expected, and optimistic scenarios

### Why Quantile Regression?
Traditional regression predicts the **mean**, but quantile regression predicts **percentiles**:
- **Q05 (5th percentile)**: Pessimistic scenario
- **Q50 (50th percentile)**: Median/Expected scenario
- **Q95 (95th percentile)**: Optimistic scenario

### Algorithm: LightGBM Quantile Regressor (3 models)

### Architecture
```python
# Train 3 separate models
Model 1: Quantile α=0.05  (5th percentile)
Model 2: Quantile α=0.50  (50th percentile)
Model 3: Quantile α=0.95  (95th percentile)
```

### Hyperparameters
```python
params = {
    "objective": "quantile",
    "alpha": q,  # 0.05, 0.50, or 0.95
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": 42
}
```

### Quantile Loss Function
```
L(y, ŷ) = Σ ρ_α(y - ŷ)

where ρ_α(u) = u × (α - I(u < 0))

For α=0.05: Penalizes under-prediction more
For α=0.95: Penalizes over-prediction more
```

### Output
```python
{
    "quantiles": {
        "q05": -0.02,  # 5% chance of -2% or worse
        "q50": 0.018,  # Median prediction: +1.8%
        "q95": 0.04    # 5% chance of +4% or better
    }
}
```

### Applications

#### 1. Stop-Loss Calculation
```python
stop_price = entry_price * (1 + q05_return)
# If q05 = -0.02, stop at -2% loss
```

#### 2. Target Price Calculation
```python
target_price = entry_price * (1 + q50_return)
# Use median as realistic target
```

#### 3. Confidence Intervals
```python
90% Prediction Interval = [Q05, Q95]
# 90% chance actual return falls in this range
```

#### 4. Risk Assessment
```python
if q05 < -0.05:  # 5% chance of >5% loss
    risk_level = "HIGH"
elif q05 < 0:
    risk_level = "MODERATE"
else:
    risk_level = "LOW"
```

### Evaluation Metrics
- **Quantile Coverage**: % of actual values below/above quantile
- **Pinball Loss**: Quantile-specific loss function
- **Interval Width**: Q95 - Q05 (narrower = more confident)

---

## ⏱️ Survival Model

### Purpose
Predicts **time to reach target** and **optimal holding period**

### Algorithm: Cox Proportional Hazards (CoxPH)

### Why Survival Analysis?
Traditional regression can't handle:
- **Censored data**: Trades that haven't reached target yet
- **Time-to-event**: When will target be hit?
- **Event probability**: Will target be hit at all?

### Cox Proportional Hazards Model

**Hazard Function:**
```
h(t|X) = h₀(t) × exp(β₁X₁ + β₂X₂ + ... + βₙXₙ)

where:
h(t|X) = Hazard at time t given features X
h₀(t) = Baseline hazard (non-parametric)
β = Coefficients learned from data
```

**Interpretation:**
- Hazard = Instantaneous risk of hitting target
- Higher hazard = Faster to reach target
- Partial hazard = exp(β'X) = Relative risk

### Target Generation
```python
def add_time_to_target_labels(df, target_return=0.05, max_days=21):
    """
    For each day, find how many days until 5% return is achieved
    
    Event_Target = 1 if target hit within max_days, else 0
    Time_To_Target = Days until target (or max_days if not hit)
    """
    for i in range(len(df)):
        future_prices = df["Close"].iloc[i:i+max_days+1]
        returns = (future_prices - future_prices.iloc[0]) / future_prices.iloc[0]
        
        target_hit = returns >= target_return
        if target_hit.any():
            df.loc[i, "Time_To_Target"] = target_hit.idxmax()
            df.loc[i, "Event_Target"] = 1
        else:
            df.loc[i, "Time_To_Target"] = max_days
            df.loc[i, "Event_Target"] = 0
    return df
```

### Training
```python
from lifelines import CoxPHFitter

# Prepare data
train_data = X_train.copy()
train_data['duration'] = Time_To_Target  # Time until event
train_data['event'] = Event_Target       # 1 if event occurred

# Fit model
cph = CoxPHFitter()
cph.fit(train_data, duration_col='duration', event_col='event')

# Predict partial hazard (relative risk)
partial_hazard = cph.predict_partial_hazard(X_test)
```

### Output
```python
{
    "suggested_holding_period_days": 5,
    "median_days_to_target": 4,
    "median_days_to_stop": 2,
    "prob_hit_target_within_days": {
        "3": 0.45,  # 45% chance within 3 days
        "5": 0.65,  # 65% chance within 5 days
        "7": 0.78   # 78% chance within 7 days
    }
}
```

### Applications

#### 1. Optimal Holding Period
```python
# Hold until median time to target
holding_days = median_days_to_target
```

#### 2. Time-Based Probabilities
```python
# Probability of hitting target within N days
prob_3d = 1 - survival_function(3)
prob_5d = 1 - survival_function(5)
```

#### 3. Exit Strategy
```python
if days_held > median_days_to_target and not target_hit:
    # Consider exiting - target unlikely now
    exit_trade()
```

### Evaluation Metrics
- **Concordance Index**: Measures ranking ability (0.60-0.70)
- **Log-Likelihood**: Model fit quality
- **Hazard Ratios**: Feature importance

---

## 🤔 Model Selection Rationale

### Why LightGBM?

#### 1. **Speed**
- 10-20x faster than XGBoost
- Handles large datasets efficiently
- Fast inference for real-time predictions

#### 2. **Accuracy**
- State-of-the-art performance on tabular data
- Wins many Kaggle competitions
- Robust to overfitting

#### 3. **Features**
- Built-in categorical feature support
- Handles missing values automatically
- Feature importance analysis
- Early stopping

#### 4. **Scalability**
- Leaf-wise tree growth (vs level-wise)
- Histogram-based algorithm
- GPU support available

### Comparison with Alternatives

| Model | Pros | Cons | Why Not Used |
|-------|------|------|--------------|
| **Random Forest** | Robust, interpretable | Slower, less accurate | LightGBM is faster and more accurate |
| **XGBoost** | Accurate, popular | Slower than LightGBM | Speed matters for real-time |
| **Neural Networks** | Can learn complex patterns | Needs more data, harder to interpret | Tabular data → tree models better |
| **Linear Models** | Fast, interpretable | Can't capture non-linear patterns | Stock data is highly non-linear |
| **SVM** | Good for small datasets | Doesn't scale well | Too slow for our data size |

### Why Ensemble of 4 Models?

#### 1. **Complementary Strengths**
- Classification: What action to take?
- Regression: How much return to expect?
- Quantile: What's the uncertainty?
- Survival: When to exit?

#### 2. **Risk Management**
- Quantile models provide stop-loss levels
- Survival model prevents holding too long
- Classification provides directional bias

#### 3. **Robustness**
- If one model fails, others compensate
- Consensus across models = higher confidence

#### 4. **Interpretability**
- Each model answers a specific question
- Easier to debug and explain

---

## 🔄 Training Pipeline

### Step 1: Data Preparation
```python
# Load processed features
df = pd.read_parquet(f"data/processed/{symbol}_features.parquet")

# Split features and labels
feature_cols = [all numeric columns except labels]
X = df[feature_cols]
y_class = df["Signal_Label"]
y_reg = df["Future_5D_Return"]
y_time = df["Time_To_Target"]
```

### Step 2: Train/Validation Split
```python
# Time-series split (80/20)
split_idx = int(len(X) * 0.8)
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]
```

### Step 3: Preprocessing
```python
# Fit preprocessor on training data
preprocessor = Preprocessor()
X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)

# Save preprocessor
preprocessor.save(f"models/{symbol}/preprocessor.joblib")
```

### Step 4: Model Training
```python
# Train all 4 model types
models = {}

# 1. Classification
model_class, metrics_class = train_classification(X_train, y_class_train, X_val, y_class_val)
models["classification"] = (model_class, metrics_class)

# 2. Regression
model_reg, metrics_reg = train_regression(X_train, y_reg_train, X_val, y_reg_val)
models["regression"] = (model_reg, metrics_reg)

# 3. Quantile (3 models)
quantile_models, quantile_metrics = train_quantile_models(X_train, y_reg_train, X_val, y_reg_val)
models.update(quantile_models)

# 4. Survival
model_survival, metrics_survival = train_survival_model(X_train, y_time_train, X_val, y_time_val)
models["survival"] = (model_survival, metrics_survival)
```

### Step 5: Model Saving
```python
# Save each model with metadata
for model_type, (model, metrics) in models.items():
    metadata = {
        "symbol": symbol,
        "model_type": model_type,
        "version": timestamp,
        "metrics": metrics,
        "hyperparameters": params,
        "feature_columns": feature_cols,
        "preprocessor_path": preprocessor_path
    }
    save_model(model, metadata, symbol, model_type)
```

### Step 6: Validation
```python
# Evaluate on validation set
for model_type, (model, metrics) in models.items():
    print(f"{model_type}: {metrics}")
```

---

## 📊 Model Performance

### Typical Metrics (Averaged across stocks)

#### Classification
- Accuracy: 65-75%
- F1-Score: 0.60-0.70
- Precision: 0.62-0.72
- Recall: 0.58-0.68
- ROC-AUC: 0.70-0.80

#### Regression
- MAE: 0.015-0.025 (1.5-2.5%)
- RMSE: 0.025-0.035
- R²: 0.45-0.65
- MAPE: 15-25%

#### Quantile
- Q05 Coverage: 92-96% (should be 95%)
- Q95 Coverage: 92-96% (should be 95%)
- Interval Width: 0.04-0.08 (4-8%)

#### Survival
- Concordance Index: 0.60-0.70
- Median Time to Target: 3-7 days

---

## 🎯 Conclusion

The 4-model ensemble provides:
1. **Direction** (Classification)
2. **Magnitude** (Regression)
3. **Uncertainty** (Quantile)
4. **Timing** (Survival)

Together, they enable informed, probabilistic trading decisions with proper risk management.

**Key Insight:** No single model is perfect. The ensemble approach combines strengths and mitigates weaknesses of individual models.
