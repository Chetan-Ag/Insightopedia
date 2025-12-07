import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from ta.trend import MACD, EMAIndicator
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
import sys
import os

# Fix path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Set environment variable for data directory instead of changing cwd
os.environ['PROJECT_ROOT'] = project_root

from src.data.fetcher import fetch_stock
from src.utils.logger import get_logger
from src.models.inference import predict_for_symbol, warmup_models
from configs.settings import DEFAULT_PERIOD

logger = get_logger("streamlit_dashboard")

st.set_page_config(page_title="Insightopedia - Stock Analysis", layout="wide", initial_sidebar_state="collapsed")

# Enhanced CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #6b7280;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .signal-buy {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(16,185,129,0.3);
    }
    
    .signal-sell {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(239,68,68,0.3);
    }
    
    .signal-hold {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(245,158,11,0.3);
    }
    
    .info-card {
        background: #1e293b;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        color: #e2e8f0;
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 600;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
        transform: translateY(-2px);
    }
    
    section[data-testid="stSidebar"] {
        background: #f9fafb;
    }
    
    .divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 2rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown("<h1 class='main-header'>📈 Insightopedia</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>AI-Powered Stock Analysis & Prediction Platform</p>", unsafe_allow_html=True)

# Search form
with st.form("ticker_search", clear_on_submit=False):
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        ticker_input = st.text_input(
            "Enter Stock Ticker",
            value="AAPL",
            placeholder="e.g., AAPL, MSFT, GOOGL, RELIANCE.NS",
            label_visibility="collapsed"
        )
        submitted = st.form_submit_button("🔍 Analyze Stock", use_container_width=True)

# Model warmup
if "warmup_done" not in st.session_state:
    try:
        with st.spinner("Initializing models..."):
            warmup_models("AAPL")
    except Exception as e:
        logger.info(f"Warmup: {e}")
    st.session_state.warmup_done = True

if not submitted and not ticker_input:
    st.info("👆 Enter a stock ticker above to begin analysis")
    st.stop()

ticker = (ticker_input or "").strip().upper()
if not ticker:
    st.error("⚠️ Please enter a valid ticker symbol")
    st.stop()

# Fetch data
@st.cache_data(ttl=600, show_spinner=False)
def _get_data(ticker: str, period: str):
    try:
        # First try to load from local cache
        from configs.settings import DATA_DIR
        parquet_path = os.path.join(DATA_DIR, f"{ticker}.parquet")
        csv_path = os.path.join(DATA_DIR, f"{ticker}.csv")
        
        df = None
        if os.path.exists(parquet_path):
            try:
                df = pd.read_parquet(parquet_path)
                logger.info(f"Loaded {ticker} from local parquet cache")
            except Exception as e:
                logger.warning(f"Failed to load parquet: {e}")
        
        if df is None and os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                logger.info(f"Loaded {ticker} from local CSV cache")
            except Exception as e:
                logger.warning(f"Failed to load CSV: {e}")
        
        # If no local data, fetch from Yahoo Finance
        if df is None or df.empty:
            logger.info(f"No local data found, fetching {ticker} from Yahoo Finance")
            df = fetch_stock(ticker)
        
        if df is None or df.empty:
            return None
        
        df = df.copy()
        if not hasattr(df.index, "tz"):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        return df
    except Exception as e:
        logger.error(f"Data fetch error: {e}")
        return None

with st.spinner(f"📊 Loading market data for {ticker}..."):
    df = _get_data(ticker, DEFAULT_PERIOD)

if df is None or df.empty:
    st.error(f"❌ No data available for {ticker}.")
    st.warning("This could mean:")
    st.markdown("""
    - The ticker symbol is incorrect
    - The stock is delisted or suspended
    - The stock has insufficient trading history
    - Yahoo Finance doesn't have data for this ticker
    """)
    st.info("💡 Try popular tickers like: AAPL, GOOGL, MSFT, TSLA, NVDA, RELIANCE.NS, TCS.NS")
    st.stop()

# Compute indicators
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c not in df.columns:
            df[c] = np.nan
    
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_12"] = EMAIndicator(df["Close"], window=12).ema_indicator()
    df["EMA_26"] = EMAIndicator(df["Close"], window=26).ema_indicator()
    df["RSI"] = RSIIndicator(df["Close"], window=14).rsi()
    
    macd = MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    
    bb = BollingerBands(df["Close"])
    df["BB_High"] = bb.bollinger_hband()
    df["BB_Low"] = bb.bollinger_lband()
    df["BB_Mid"] = (df["BB_High"] + df["BB_Low"]) / 2
    
    try:
        df["ATR_14"] = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=14).average_true_range()
    except Exception:
        df["ATR_14"] = (df["High"] - df["Low"]).rolling(14).mean()
    
    return df

df = compute_indicators(df)

# Key metrics
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
last_close = df["Close"].iloc[-1]
prev_close = df["Close"].iloc[-2] if len(df) > 1 else last_close
change_pct = (last_close / prev_close - 1) * 100 if prev_close != 0 else 0.0
volume = df["Volume"].iloc[-1] if "Volume" in df.columns else 0
high_52w = df["High"].tail(252).max() if len(df) >= 252 else df["High"].max()
low_52w = df["Low"].tail(252).min() if len(df) >= 252 else df["Low"].min()

metrics_cols = st.columns(5)
metrics_cols[0].metric("💰 Current Price", f"${last_close:.2f}", f"{change_pct:+.2f}%")
metrics_cols[1].metric("📊 Volume", f"{volume:,.0f}")
metrics_cols[2].metric("📈 52W High", f"${high_52w:.2f}")
metrics_cols[3].metric("📉 52W Low", f"${low_52w:.2f}")
atr_val = df["ATR_14"].iloc[-1] if "ATR_14" in df.columns and not np.isnan(df["ATR_14"].iloc[-1]) else 0
metrics_cols[4].metric("🎯 ATR (14)", f"${atr_val:.2f}")

# Charts
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
col_chart, col_summary = st.columns([2.5, 1])

with col_chart:
    st.subheader(f"📊 {ticker} Price Chart")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], 
        low=df["Low"], close=df["Close"], name="Price"
    ))
    
    if "SMA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20", 
                                line=dict(color="#3b82f6", width=2)))
    if "SMA_50" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50", 
                                line=dict(color="#f59e0b", width=2)))
    
    if "BB_High" in df.columns and "BB_Low" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_High"], name="BB High", 
                                line=dict(color="rgba(150,150,150,0.3)", width=1), 
                                showlegend=False))
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_Low"], name="BB Low", 
                                line=dict(color="rgba(150,150,150,0.3)", width=1), 
                                fill='tonexty', fillcolor='rgba(150,150,150,0.1)', 
                                showlegend=False))
    
    fig.update_layout(
        height=500, 
        xaxis_rangeslider_visible=False, 
        template="plotly_white",
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

with col_summary:
    st.subheader("📋 Technical Summary")
    
    rsi_val = df["RSI"].iloc[-1] if "RSI" in df.columns and not np.isnan(df["RSI"].iloc[-1]) else 50
    if rsi_val > 70:
        rsi_status = "🔴 Overbought"
    elif rsi_val < 30:
        rsi_status = "🟢 Oversold"
    else:
        rsi_status = "🟡 Neutral"
    
    st.metric("RSI (14)", f"{rsi_val:.1f}", rsi_status)
    
    macd_val = df["MACD"].iloc[-1] if "MACD" in df.columns else 0
    macd_sig = df["MACD_Signal"].iloc[-1] if "MACD_Signal" in df.columns else 0
    macd_status = "🟢 Bullish" if macd_val > macd_sig else "🔴 Bearish"
    st.metric("MACD", f"{macd_val:.2f}", macd_status)
    
    sma20 = df["SMA_20"].iloc[-1] if "SMA_20" in df.columns and not np.isnan(df["SMA_20"].iloc[-1]) else last_close
    sma50 = df["SMA_50"].iloc[-1] if "SMA_50" in df.columns and not np.isnan(df["SMA_50"].iloc[-1]) else last_close
    trend = "🟢 Uptrend" if sma20 > sma50 else "🔴 Downtrend"
    st.metric("Trend", trend)
    
    st.markdown("<div class='info-card'>", unsafe_allow_html=True)
    st.markdown(f"**Data Range:** {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
    st.markdown(f"**Total Days:** {len(df)}")
    st.markdown("</div>", unsafe_allow_html=True)

# RSI and MACD indicators
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
ind_col1, ind_col2 = st.columns(2)

with ind_col1:
    st.subheader("📉 RSI Indicator")
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI", 
                                 line=dict(color="#8b5cf6", width=2)))
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ef4444", annotation_text="Overbought")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="#10b981", annotation_text="Oversold")
    fig_rsi.update_layout(height=280, template="plotly_white", hovermode='x unified')
    st.plotly_chart(fig_rsi, use_container_width=True)

with ind_col2:
    st.subheader("📊 MACD Indicator")
    fig_macd = go.Figure()
    fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", 
                                  line=dict(color="#3b82f6", width=2)))
    fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", 
                                  line=dict(color="#f59e0b", width=2)))
    colors = ['#10b981' if val > 0 else '#ef4444' for val in df["MACD_Hist"]]
    fig_macd.add_bar(x=df.index, y=df["MACD_Hist"], name="Histogram", marker_color=colors)
    fig_macd.update_layout(height=280, template="plotly_white", hovermode='x unified')
    st.plotly_chart(fig_macd, use_container_width=True)

# Model prediction
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.subheader("🤖 AI Model Prediction")

with st.spinner("🔮 Running AI analysis..."):
    try:
        pred = predict_for_symbol(ticker, raw_df=df)
        
        # Auto-train if model missing
        if pred and "error" in pred and "classification model missing" in pred.get('error', ''):
            st.warning(f"⚠️ No trained model found for {ticker}. Training now...")
            
            with st.spinner(f"🔧 Training models for {ticker}... This may take 1-2 minutes."):
                try:
                    from src.data.fetcher import fetch_stock
                    from src.features.feature_builder import build_features
                    from src.labels.label_builder import build_labels
                    from src.models.trainer import train_all_models
                    import os
                    from configs.settings import DATA_DIR
                    
                    # Build features and labels
                    df_train = fetch_stock(ticker)
                    df_train = build_features(df_train, symbol=ticker)
                    df_train = build_labels(df_train)
                    
                    # Save processed data
                    output_path = os.path.join(DATA_DIR, "processed", f"{ticker}_features.parquet")
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)
                    df_train.to_parquet(output_path)
                    
                    # Train models
                    train_all_models(ticker)
                    
                    st.success(f"✅ Models trained successfully for {ticker}!")
                    
                    # Retry prediction
                    pred = predict_for_symbol(ticker, raw_df=df)
                    
                except Exception as train_error:
                    error_msg = str(train_error)
                    if "too small" in error_msg.lower() or "0 rows" in error_msg or "100" in error_msg:
                        st.error(f"❌ Cannot train model: Insufficient data for {ticker}")
                        st.info("💡 This ticker needs at least 100 days of trading history. Try: AAPL, GOOGL, MSFT, TSLA")
                    else:
                        st.error(f"❌ Training failed: {error_msg}")
                    pred = None
        elif pred and "error" in pred:
            st.error(f"❌ Model error: {pred.get('error')}")
            with st.expander("Show prediction data"):
                st.json(pred)
            pred = None
    except Exception as e:
        st.error(f"❌ Model inference failed: {str(e)}")
        logger.error(f"Inference error: {e}")
        pred = None

if pred is None or pred.get("error"):
    st.warning("⚠️ No AI prediction available for this ticker.")
    st.info("📝 Showing technical analysis only. To get AI predictions, train models first using the training pipeline.")
    
    # Show basic technical summary as fallback
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.subheader("📊 Technical Analysis Summary")
    
    summary_cols = st.columns(3)
    with summary_cols[0]:
        st.markdown("**Price Action**")
        st.write(f"Current: ${last_close:.2f}")
        st.write(f"Change: {change_pct:+.2f}%")
        st.write(f"52W Range: ${low_52w:.2f} - ${high_52w:.2f}")
    
    with summary_cols[1]:
        st.markdown("**Indicators**")
        st.write(f"RSI: {rsi_val:.1f} ({rsi_status})")
        st.write(f"MACD: {macd_status}")
        st.write(f"Trend: {trend}")
    
    with summary_cols[2]:
        st.markdown("**Volatility**")
        st.write(f"ATR: ${atr_val:.2f}")
        st.write(f"Volume: {volume:,.0f}")
    
    st.markdown("---")
    st.info("🚀 To enable AI predictions, run the model training pipeline for this ticker.")
    st.stop()

# Helper functions
def fmt_pct(x):
    if x is None:
        return "N/A"
    try:
        return f"{x*100:.2f}%"
    except:
        return "N/A"

def fmt_money(x):
    if x is None:
        return "N/A"
    try:
        return f"${x:,.2f}"
    except:
        return "N/A"

# Signal display with safe defaults
signal = pred.get("signal", "N/A")
conf = pred.get("confidence", 0)
entry = pred.get("entry")
target = pred.get("target")
stop = pred.get("stop")
pct_expected = pred.get("pct")
prob_no_loss = pred.get("prob_no_loss")
prob_hit_target = pred.get("prob_hit_target")
holding = pred.get("holding", {})

# Debug info
if signal == "N/A" or entry is None:
    st.warning("⚠️ Prediction data is incomplete. Showing available information only.")
    with st.expander("🔍 Debug: View raw prediction"):
        st.json(pred)

signal_col1, signal_col2, signal_col3 = st.columns([2, 2, 2])

with signal_col1:
    st.markdown(f"**Symbol:** {pred.get('symbol', ticker)}")
    st.markdown(f"**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    
    # Quick probability summary
    if prob_no_loss and prob_hit_target:
        st.markdown(f"""
        <div style='background: #1e293b; padding: 0.5rem; border-radius: 6px; margin-top: 0.5rem; border: 1px solid #475569;'>
        <small style='color: #e2e8f0;'>📊 <strong>Quick Stats:</strong><br>
        No Loss: {prob_no_loss*100:.0f}% | Hit Target: {prob_hit_target*100:.0f}%</small>
        </div>
        """, unsafe_allow_html=True)

with signal_col2:
    if "BUY" in signal.upper():
        st.markdown(f"<div class='signal-buy'>🚀 {signal}</div>", unsafe_allow_html=True)
        # Warning if counter-trend
        if "Downtrend" in trend:
            st.warning("⚠️ Counter-trend signal: BUY in downtrend (higher risk)")
    elif "SELL" in signal.upper():
        st.markdown(f"<div class='signal-sell'>📉 {signal}</div>", unsafe_allow_html=True)
        # Warning if counter-trend
        if "Uptrend" in trend:
            st.warning("⚠️ Counter-trend signal: SELL in uptrend (higher risk)")
    else:
        st.markdown(f"<div class='signal-hold'>⏸️ {signal}</div>", unsafe_allow_html=True)

with signal_col3:
    st.metric("🎯 Confidence", f"{conf*100:.1f}%" if conf else "N/A")
    
    # Show confidence as probability
    if conf > 0:
        st.markdown(f"<small>🎲 {signal} Strength: {conf*100:.1f}%</small>", unsafe_allow_html=True)

# Trade details
st.markdown("### 💼 Trade Setup")
trade_cols = st.columns(4)
trade_cols[0].metric("🎯 Entry Price", fmt_money(entry) if entry else "N/A")
trade_cols[1].metric("🎁 Target Price", fmt_money(target) if target else "N/A")
trade_cols[2].metric("🛡️ Stop Loss", fmt_money(stop) if stop else "N/A")
trade_cols[3].metric("📈 Expected Return", fmt_pct(pct_expected) if pct_expected else "N/A")

# Probabilities - Enhanced with all classification probabilities
st.markdown("### 📊 Probability Analysis")

# Get TRUE class probabilities from model
class_probs = pred.get("probs", {})
regression_pct = None

# Display true model probabilities
if class_probs and len(class_probs) > 0:
    # Display all classification probabilities
    st.markdown("#### 🎲 Signal Probabilities (Model Output)")
    prob_signal_cols = st.columns(3)
    
    buy_prob = class_probs.get("BUY", 0.0)
    hold_prob = class_probs.get("HOLD", 0.0)
    sell_prob = class_probs.get("SELL", 0.0)
    
    # Format with proper handling of 0 values
    buy_pct = f"{buy_prob*100:.2f}%" if buy_prob > 0 else "0.00%"
    hold_pct = f"{hold_prob*100:.2f}%" if hold_prob > 0 else "0.00%"
    sell_pct = f"{sell_prob*100:.2f}%" if sell_prob > 0 else "0.00%"
    
    prob_signal_cols[0].metric("🟢 BUY Probability", buy_pct)
    prob_signal_cols[1].metric("🟡 HOLD Probability", hold_pct)
    prob_signal_cols[2].metric("🔴 SELL Probability", sell_pct)
    
    # Add interpretation
    if sell_prob == 0:
        st.info("ℹ️ SELL probability is 0% - Model sees no bearish signals. This is normal for strong bullish setups.")
    elif buy_prob == 0:
        st.info("ℹ️ BUY probability is 0% - Model sees no bullish signals. This is normal for strong bearish setups.")
    
    # Visual bar chart for probabilities
    fig_probs = go.Figure()
    signals = ["BUY", "HOLD", "SELL"]
    probs = [class_probs.get(s, 0.0) * 100 for s in signals]
    colors = ["#10b981", "#f59e0b", "#ef4444"]
    
    # Format text labels to show 0.00% for zero values
    text_labels = []
    for p in probs:
        if p == 0:
            text_labels.append("0.00%")
        elif p < 0.01:
            text_labels.append(f"{p:.2f}%")
        else:
            text_labels.append(f"{p:.1f}%")
    
    fig_probs.add_trace(go.Bar(
        x=signals,
        y=probs,
        marker_color=colors,
        text=text_labels,
        textposition='outside',
        textfont=dict(size=14, color='#1f2937')
    ))
    fig_probs.update_layout(
        height=280,
        template="plotly_white",
        showlegend=False,
        yaxis_title="Probability (%)",
        yaxis_range=[0, max(105, max(probs) * 1.15)],  # Dynamic range with padding
        title="Model Confidence Distribution"
    )
    st.plotly_chart(fig_probs, use_container_width=True)
    
    # Show probability sum validation
    total_prob = sum(probs)
    if abs(total_prob - 100) > 0.1:
        st.warning(f"⚠️ Probabilities sum to {total_prob:.1f}% (should be 100%)")
    st.markdown("---")

# Outcome probabilities with enhanced display
st.markdown("#### 🎯 Outcome Probabilities")

# Create comprehensive probability display
outcome_cols = st.columns(4)
outcome_cols[0].metric("✅ Prob. No Loss", fmt_pct(prob_no_loss) if prob_no_loss else "N/A")
outcome_cols[1].metric("🎯 Prob. Hit Target", fmt_pct(prob_hit_target) if prob_hit_target else "N/A")

# Calculate probability of loss
if prob_no_loss is not None:
    prob_loss = 1 - prob_no_loss
    outcome_cols[2].metric("⚠️ Prob. Loss", fmt_pct(prob_loss))
else:
    prob_loss = None
    outcome_cols[2].metric("⚠️ Prob. Loss", "N/A")

outcome_cols[3].metric("⏱️ Holding Period", f"{holding.get('suggested_holding_period_days', 'N/A')} days")

# Additional probability insights
if prob_no_loss is not None and prob_hit_target is not None:
    st.markdown(f"""
    <div class='info-card'>
    <strong>🧠 Probability Insights:</strong><br>
    • Success Rate: {prob_hit_target*100:.1f}% chance of reaching target price<br>
    • Safety Margin: {prob_no_loss*100:.1f}% chance of avoiding losses<br>
    • Risk Level: {prob_loss*100:.1f}% chance of hitting stop loss<br>
    • Confidence Score: {conf*100:.1f}% model confidence in {signal} signal
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("💡 Probability metrics require trained models. Some values may not be available.")

# Holding Period Probabilities
prob_hit_within = holding.get("prob_hit_target_within_days", {}) if holding else {}
if prob_hit_within and len(prob_hit_within) > 0:
    st.markdown("#### ⏱️ Time-Based Probabilities")
    st.markdown("**Probability of Hitting Target Within:**")
    time_prob_cols = st.columns(len(prob_hit_within))
    for idx, (days, prob) in enumerate(sorted(prob_hit_within.items(), key=lambda x: int(x[0]))):
        time_prob_cols[idx].metric(f"{days} Days", fmt_pct(prob))
    
    # Visual timeline chart
    days_list = sorted([int(d) for d in prob_hit_within.keys()])
    probs_list = [prob_hit_within[str(d)] * 100 for d in days_list]
    
    fig_timeline = go.Figure()
    fig_timeline.add_trace(go.Scatter(
        x=days_list,
        y=probs_list,
        mode='lines+markers',
        line=dict(color='#667eea', width=3),
        marker=dict(size=10, color='#764ba2'),
        fill='tozeroy',
        fillcolor='rgba(102,126,234,0.2)'
    ))
    fig_timeline.update_layout(
        height=250,
        template="plotly_white",
        xaxis_title="Days",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 100],
        showlegend=False
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

# Risk-Reward
if entry and target and stop and (entry - stop) != 0:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### ⚖️ Risk-Reward Analysis")
    rr_cols = st.columns(2)
    with rr_cols[0]:
        rr_ratio = abs((target - entry) / (entry - stop))
        st.markdown(f"""
        <div class='info-card'>
        <strong>Risk-Reward Ratio:</strong> {rr_ratio:.2f}:1<br>
        <strong>Potential Gain:</strong> {fmt_money(target - entry)} ({fmt_pct((target - entry) / entry)})<br>
        <strong>Potential Loss:</strong> {fmt_money(entry - stop)} ({fmt_pct((entry - stop) / entry)})
        </div>
        """, unsafe_allow_html=True)
    
    with rr_cols[1]:
        expected_value = (prob_hit_target or 0) * (target - entry) + (1 - (prob_no_loss or 0)) * (stop - entry)
        win_rate_needed = (1 / (1 + rr_ratio)) * 100 if rr_ratio > 0 else 50
        st.markdown(f"""
        <div class='info-card'>
        <strong>Expected Value:</strong> {fmt_money(expected_value)}<br>
        <strong>Win Rate Needed:</strong> {win_rate_needed:.1f}%<br>
        <strong>Actual Win Probability:</strong> {fmt_pct(prob_hit_target) if prob_hit_target else 'N/A'}
        </div>
        """, unsafe_allow_html=True)

# Future price series
fps = pred.get("future_price_series", {})
if fps:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### 🔮 Future Price Forecasts")
    
    for horizon in sorted(fps.keys(), key=lambda x: int(x.replace("D", "")) if "D" in str(x) else 0):
        hdata = fps[horizon]
        with st.expander(f"📅 {horizon} Forecast", expanded=True):
            fcols = st.columns(3)
            q05 = hdata.get("q05")
            q50 = hdata.get("q50")
            q95 = hdata.get("q95")
            
            fcols[0].metric("Pessimistic (5%)", fmt_money(q05), 
                           fmt_pct((q05 / entry - 1)) if q05 and entry else "")
            fcols[1].metric("Expected (50%)", fmt_money(q50), 
                           fmt_pct((q50 / entry - 1)) if q50 and entry else "")
            fcols[2].metric("Optimistic (95%)", fmt_money(q95), 
                           fmt_pct((q95 / entry - 1)) if q95 and entry else "")

# Stop losses
psl = pred.get("possible_stop_losses", [])
if psl:
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("### 🛡️ Alternative Stop Loss Levels")
    
    df_psl = pd.DataFrame(psl)
    if "confidence" in df_psl.columns:
        df_psl["confidence"] = df_psl["confidence"].apply(lambda x: f"{x*100:.0f}%" if x else "N/A")
    if "price" in df_psl.columns:
        df_psl["price"] = df_psl["price"].apply(fmt_money)
    
    st.dataframe(df_psl, use_container_width=True, hide_index=True)
    
    try:
        # Better strategy: balance tightness and confidence
        # Score = confidence * (1 - distance_from_entry)
        if entry:
            scored = []
            for s in psl:
                price = s.get('price', entry)
                conf = s.get('confidence', 0)
                distance = abs(entry - price) / entry
                score = conf * (1 - distance * 2)  # Penalize far stops
                scored.append((score, s))
            rec = max(scored, key=lambda x: x[0])[1]
        else:
            rec = max(psl, key=lambda x: x.get("confidence", 0))
        
        st.info(f"💡 **Recommended:** {fmt_money(rec['price'])} ({rec.get('method', 'N/A')}) - Confidence: {rec.get('confidence', 0)*100:.0f}%")
    except:
        pass

# Position sizing
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown("### 💰 Position Sizing Calculator")

ps_col1, ps_col2 = st.columns(2)
with ps_col1:
    portfolio = st.number_input("Portfolio Value ($)", value=10000, step=1000, min_value=100)
with ps_col2:
    risk_pct = st.slider("Risk Per Trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

if stop and entry and entry != stop:
    risk_amount = portfolio * (risk_pct / 100)
    risk_per_share = abs(entry - stop)
    size = int(risk_amount / risk_per_share)
    invested = size * entry
    
    ps_result_cols = st.columns(4)
    ps_result_cols[0].metric("💵 Risk Amount", fmt_money(risk_amount))
    ps_result_cols[1].metric("📦 Position Size", f"{size:,} shares")
    ps_result_cols[2].metric("💼 Investment", fmt_money(invested))
    
    if target:
        potential_profit = (target - entry) * size
        ps_result_cols[3].metric("🎁 Potential Profit", fmt_money(potential_profit))

# Model metadata with prediction details
meta = pred.get("meta", {})
if meta:
    with st.expander("🔧 Model Information & Prediction Details"):
        models_used = meta.get("models", {})
        if models_used:
            st.markdown("**Models Used:**")
            for k, v in models_used.items():
                if isinstance(v, dict):
                    st.markdown(f"- **{k}**: {v.get('version', 'N/A')} ({v.get('pipeline', 'N/A')})")
                else:
                    st.markdown(f"- **{k}**: {v}")
        
        # Show prediction details
        st.markdown("---")
        st.markdown("**Prediction Summary:**")
        st.markdown(f"- Signal: **{signal}** (Confidence: {conf*100:.1f}%)")
        
        if class_probs:
            st.markdown("*True Class Probabilities:*")
            for sig, prob in class_probs.items():
                st.markdown(f"  - {sig}: {prob*100:.2f}%")
        
        st.markdown(f"- Entry: {fmt_money(entry)} | Target: {fmt_money(target)} | Stop: {fmt_money(stop)}")
        st.markdown(f"- Expected Return: {fmt_pct(pct_expected)}")
        st.markdown(f"- Prob. No Loss: {fmt_pct(prob_no_loss)} | Prob. Hit Target: {fmt_pct(prob_hit_target)}")
        
        feat_list = meta.get("feature_columns", [])
        if feat_list:
            st.markdown("---")
            st.markdown(f"**Features:** {len(feat_list)} technical indicators")
            with st.expander("View all features"):
                st.write(", ".join(feat_list))
        
        # Show full prediction JSON
        with st.expander("View raw prediction JSON"):
            st.json(pred)

# Footer
st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
st.markdown(f"""
<div style='text-align: center; color: #6b7280; padding: 2rem 0;'>
    <p>📊 Data provided by Yahoo Finance | 🤖 Powered by AI/ML Models</p>
    <p style='font-size: 0.9rem;'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 
    <strong>Disclaimer:</strong> This is not financial advice. Always do your own research.</p>
</div>
""", unsafe_allow_html=True)
