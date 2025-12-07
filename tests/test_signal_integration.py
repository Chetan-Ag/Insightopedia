import pandas as pd
import numpy as np
import sys
sys.path.append('e:\\Projects\\Fintech\\Insightopedia')

from src.labels.label_builder import build_labels

def test_full_label_pipeline():
    """Test signal classification in the full label building pipeline."""
    
    print("=" * 60)
    print("INTEGRATION TEST: Full Label Pipeline")
    print("=" * 60)
    
    # Create sample stock data
    dates = pd.date_range('2024-01-01', periods=30, freq='D')
    np.random.seed(42)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': 100 + np.random.randn(30) * 2,
        'High': 102 + np.random.randn(30) * 2,
        'Low': 98 + np.random.randn(30) * 2,
        'Close': 100 + np.random.randn(30) * 2,
        'Volume': 1000000 + np.random.randint(-100000, 100000, 30),
        'ATR_14': np.full(30, 2.0)  # Mock ATR
    })
    df.set_index('Date', inplace=True)
    
    # Build labels
    df_labeled = build_labels(df, buy_threshold=0.02, sell_threshold=-0.02)
    
    # Check that Signal_Label column exists
    assert 'Signal_Label' in df_labeled.columns, "Signal_Label column missing"
    
    # Check that all signals are valid
    valid_signals = {'BUY', 'SELL', 'HOLD'}
    actual_signals = set(df_labeled['Signal_Label'].unique())
    assert actual_signals.issubset(valid_signals), f"Invalid signals found: {actual_signals - valid_signals}"
    
    # Check boundary logic with specific test
    test_df = pd.DataFrame({
        'Close': [100, 100, 100],
        'ATR_14': [2.0, 2.0, 2.0]
    })
    
    # Manually add future returns
    test_df['Future_5D_Return'] = [0.02, -0.02, 0.015]
    
    from src.labels.label_builder import add_signal_labels
    test_df = add_signal_labels(test_df, buy_threshold=0.02, sell_threshold=-0.02)
    
    # Verify boundary conditions
    assert test_df.iloc[0]['Signal_Label'] == 'BUY', "Boundary +2% should be BUY"
    assert test_df.iloc[1]['Signal_Label'] == 'SELL', "Boundary -2% should be SELL"
    assert test_df.iloc[2]['Signal_Label'] == 'HOLD', "1.5% should be HOLD"
    
    print("\nSignal_Label column created successfully")
    print(f"Valid signals: {actual_signals}")
    print("Boundary conditions correct:")
    print("  - Return >= +2.0% -> BUY")
    print("  - Return <= -2.0% -> SELL")
    print("  - -2.0% < Return < +2.0% -> HOLD")
    
    print("\n" + "=" * 60)
    print("ALL INTEGRATION TESTS PASSED")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = test_full_label_pipeline()
    sys.exit(0 if success else 1)
