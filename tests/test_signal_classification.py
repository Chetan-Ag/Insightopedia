import pandas as pd
import numpy as np
import sys
sys.path.append('e:\\Projects\\Fintech\\Insightopedia')

from src.labels.label_builder import add_signal_labels

def test_signal_classification():
    """Test if signal classification logic correctly assigns BUY, SELL, HOLD labels."""
    
    print("=" * 60)
    print("SIGNAL CLASSIFICATION TEST")
    print("=" * 60)
    
    # Test parameters
    buy_threshold = 0.02   # 2% gain
    sell_threshold = -0.02  # 2% loss
    
    # Create test data with known future returns
    test_cases = [
        # (Future_5D_Return, Expected_Signal)
        (0.05, "BUY"),      # 5% gain -> BUY
        (0.03, "BUY"),      # 3% gain -> BUY
        (0.02, "BUY"),      # Exactly 2% -> BUY (boundary)
        (0.015, "HOLD"),    # 1.5% gain -> HOLD
        (0.01, "HOLD"),     # 1% gain -> HOLD
        (0.0, "HOLD"),      # No change -> HOLD
        (-0.01, "HOLD"),    # -1% loss -> HOLD
        (-0.015, "HOLD"),   # -1.5% loss -> HOLD
        (-0.02, "SELL"),    # Exactly -2% -> SELL (boundary)
        (-0.03, "SELL"),    # -3% loss -> SELL
        (-0.05, "SELL"),    # -5% loss -> SELL
    ]
    
    # Create DataFrame
    df = pd.DataFrame({
        'Close': [100] * len(test_cases),
        'Future_5D_Return': [tc[0] for tc in test_cases]
    })
    
    # Apply signal classification
    df = add_signal_labels(df, buy_threshold=buy_threshold, sell_threshold=sell_threshold)
    
    # Verify results
    print(f"\nThresholds: BUY >= {buy_threshold*100}%, SELL <= {sell_threshold*100}%\n")
    print(f"{'Future Return':<15} {'Expected':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 50)
    
    all_passed = True
    for i, (future_return, expected_signal) in enumerate(test_cases):
        actual_signal = df.iloc[i]['Signal_Label']
        status = "PASS" if actual_signal == expected_signal else "FAIL"
        
        if actual_signal != expected_signal:
            all_passed = False
        
        print(f"{future_return*100:>6.1f}%{'':<8} {expected_signal:<10} {actual_signal:<10} {status:<10}")
    
    print("\n" + "=" * 60)
    
    # Summary
    if all_passed:
        print("ALL TESTS PASSED - Signal classification logic is CORRECT")
    else:
        print("SOME TESTS FAILED - Signal classification logic has ISSUES")
    
    print("=" * 60)
    
    # Additional validation: Check distribution
    print("\n\nSIGNAL DISTRIBUTION:")
    print("-" * 30)
    signal_counts = df['Signal_Label'].value_counts()
    for signal, count in signal_counts.items():
        print(f"{signal}: {count} ({count/len(df)*100:.1f}%)")
    
    return all_passed

if __name__ == "__main__":
    success = test_signal_classification()
    sys.exit(0 if success else 1)
