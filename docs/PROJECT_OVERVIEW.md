# Insightopedia - AI-Powered Stock Trading Platform

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Project Structure](#project-structure)
6. [Data Flow](#data-flow)

---

## 🎯 Project Overview

**Insightopedia** is an advanced AI-powered stock trading analysis platform that combines machine learning, technical analysis, and quantitative finance to provide actionable trading signals with probabilistic predictions.

### Mission
To democratize algorithmic trading by providing retail traders with institutional-grade AI predictions, risk management, and trade setup recommendations.

### Core Capabilities
- **Multi-Model AI Predictions**: Classification, Regression, Quantile, and Survival models
- **Real-Time Analysis**: Live stock data fetching and instant predictions
- **Risk Management**: Automated stop-loss, target price, and position sizing
- **Probability-Based Signals**: BUY/HOLD/SELL with confidence scores
- **Interactive Dashboard**: Beautiful Streamlit-based UI with charts and analytics

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                            │
│                   (Streamlit Dashboard)                          │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    INFERENCE ENGINE                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │Classification│  │  Regression  │  │   Quantile   │          │
│  │    Model     │  │    Model     │  │   Models     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────┐  ┌──────────────┐                            │
│  │   Survival   │  │ Preprocessor │                            │
│  │    Model     │  │              │                            │
│  └──────────────┘  └──────────────┘                            │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FEATURE ENGINEERING                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ Technical Indicators: RSI, MACD, Bollinger Bands, ATR   │   │
│  │ Price Features: Returns, Volatility, Volume              │   │
│  │ Advanced: ADX, MFI, OBV, Donchian Channels              │   │
│  └──────────────────────────────────────────────────────────┘   │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      DATA LAYER                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Yahoo Finance│  │ Local Cache  │  │ Model Store  │          │
│  │     API      │  │ (Parquet)    │  │  (Registry)  │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 1. **Multi-Model Ensemble Prediction**
- **Classification Model**: Predicts BUY/HOLD/SELL signals with probability distribution
- **Regression Model**: Forecasts expected return percentage
- **Quantile Models**: Provides pessimistic (5%), expected (50%), and optimistic (95%) scenarios
- **Survival Model**: Estimates optimal holding period and time-to-target

### 2. **Advanced Technical Analysis**
- 10+ technical indicators computed in real-time
- Trend detection (SMA, EMA crossovers)
- Momentum indicators (RSI, MACD, ROC)
- Volatility measures (Bollinger Bands, ATR)
- Volume analysis (OBV, MFI)

### 3. **Risk Management**
- **Automated Stop-Loss**: Multiple methods (ATR-based, quantile-based, technical levels)
- **Target Price Calculation**: Based on quantile predictions and risk-reward ratios
- **Position Sizing**: Kelly Criterion and fixed-risk position sizing
- **Probability Analysis**: Prob. of no loss, prob. of hitting target

### 4. **Interactive Dashboard**
- Real-time price charts with technical overlays
- Probability distribution visualizations
- Trade setup recommendations
- Risk-reward analysis
- Historical performance metrics

### 5. **Intelligent Data Management**
- Local caching for fast access
- Automatic data validation and cleaning
- Support for US and Indian stocks (NSE/BSE)
- Incremental model training

---

## 🛠️ Technology Stack

### Core Technologies
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **ML Framework** | LightGBM | Gradient boosting for all models |
| **Data Processing** | Pandas, NumPy | Data manipulation and numerical computing |
| **Technical Analysis** | TA-Lib, Custom | Indicator computation |
| **Survival Analysis** | Lifelines | Cox Proportional Hazards model |
| **Data Source** | yfinance | Stock data fetching |
| **Storage** | Parquet, Joblib | Efficient data and model storage |
| **UI Framework** | Streamlit | Interactive web dashboard |
| **Visualization** | Plotly | Interactive charts |
| **Calibration** | Scikit-learn | Probability calibration |

---

## 📁 Project Structure

```
Insightopedia/
│
├── configs/                    # Configuration files
│   ├── __init__.py
│   └── settings.py            # Global settings and constants
│
├── src/                       # Source code
│   ├── data/                  # Data fetching and validation
│   │   ├── fetcher.py        # Yahoo Finance data fetcher
│   │   └── validator.py      # Data quality validation
│   │
│   ├── features/              # Feature engineering
│   │   ├── indicators.py     # Technical indicators
│   │   └── feature_builder.py # Feature pipeline
│   │
│   ├── labels/                # Label generation
│   │   └── label_builder.py  # Future returns and signals
│   │
│   ├── models/                # ML models
│   │   ├── trainer.py        # Model training pipeline
│   │   ├── inference.py      # Prediction engine
│   │   ├── preprocessor.py   # Feature preprocessing
│   │   ├── model_registry.py # Model versioning
│   │   ├── evaluate.py       # Model evaluation
│   │   └── backtest.py       # Backtesting engine
│   │
│   └── utils/                 # Utilities
│       ├── logger.py         # Logging configuration
│       └── paths.py          # Path management
│
├── dashboard/                 # Streamlit dashboard
│   └── streamlit_app.py      # Main dashboard application
│
├── data/                      # Data storage
│   ├── *.parquet             # Raw stock data
│   ├── processed/            # Processed features
│   └── models/               # Trained models
│
├── logs/                      # Application logs
│
├── tests/                     # Test suite
│
└── docs/                      # Documentation
```

---

## 🔄 Data Flow

### 1. Data Acquisition
```
User Input (Ticker) → Yahoo Finance API → Raw OHLCV Data → Local Cache (Parquet)
```

### 2. Feature Engineering
```
Raw Data → Technical Indicators → Price Features → Feature Matrix (44 features)
```

### 3. Label Generation
```
Feature Matrix → Future Returns → Signal Labels → Training Dataset
```

### 4. Model Training
```
Training Dataset → Train/Val Split → Preprocessing → Model Training → Model Registry
```

### 5. Inference
```
New Data → Feature Engineering → Preprocessing → Model Ensemble → Predictions → Dashboard
```

### 6. Trade Signal Generation
```
Predictions → Risk Calculation → Entry/Target/Stop → Position Sizing → Trade Setup
```

---

## 🚀 Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Run dashboard
streamlit run dashboard/streamlit_app.py
```

---

## ⚠️ Disclaimer

This platform is for educational purposes only. Not financial advice. Trading involves substantial risk.

---

**Built with ❤️ for traders, by traders**
