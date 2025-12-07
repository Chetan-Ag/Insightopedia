import pandas as pd
import numpy as np
import sys
sys.path.append('e:\\Projects\\Fintech\\Insightopedia')

def analyze_pd_cut_behavior():
    """Analyze how pd.cut handles boundary conditions."""
    
    print("=" * 70)
    print("DETAILED ANALYSIS: pd.cut() BOUNDARY BEHAVIOR")
    print("=" * 70)
    
    buy_threshold = 0.02
    sell_threshold = -0.02
    
    # Test boundary values
    test_values = [-0.03, -0.02, -0.019, 0.0, 0.019, 0.02, 0.03]
    
    df = pd.DataFrame({'Future_5D_Return': test_values})
    
    # Current implementation (from label_builder.py)
    df['Signal_Current'] = pd.cut(
        df['Future_5D_Return'],
        bins=[-999, sell_threshold, buy_threshold, 999],
        labels=["SELL", "HOLD", "BUY"]
    )
    
    # Fixed implementation with right=False (left-inclusive)
    df['Signal_Fixed'] = pd.cut(
        df['Future_5D_Return'],
        bins=[-999, sell_threshold, buy_threshold, 999],
        labels=["SELL", "HOLD", "BUY"],
        right=False
    )
    
    print(f"\nBins: [-999, {sell_threshold}, {buy_threshold}, 999]")
    print(f"\nCurrent: right=True (default) - intervals are (a, b]")
    print(f"Fixed:   right=False - intervals are [a, b)\n")
    
    print(f"{'Value':<10} {'Current':<12} {'Fixed':<12} {'Expected':<12}")
    print("-" * 50)
    
    for i, val in enumerate(test_values):
        current = df.iloc[i]['Signal_Current']
        fixed = df.iloc[i]['Signal_Fixed']
        
        # Determine expected
        if val <= sell_threshold:
            expected = "SELL"
        elif val >= buy_threshold:
            expected = "BUY"
        else:
            expected = "HOLD"
        
        print(f"{val:<10.3f} {str(current):<12} {str(fixed):<12} {expected:<12}")
    
    print("\n" + "=" * 70)
    print("ISSUE IDENTIFIED:")
    print("-" * 70)
    print("pd.cut() with right=True (default) creates intervals:")
    print(f"  SELL:  (-999, {sell_threshold}]  <- includes {sell_threshold}")
    print(f"  HOLD:  ({sell_threshold}, {buy_threshold}]  <- includes {buy_threshold}")
    print(f"  BUY:   ({buy_threshold}, 999]")
    print("\nThis means:")
    print(f"  - Value = {sell_threshold} falls in SELL (correct)")
    print(f"  - Value = {buy_threshold} falls in HOLD (WRONG! Should be BUY)")
    print("=" * 70)

def test_correct_logic():
    """Test the corrected signal classification logic."""
    
    print("\n\n" + "=" * 70)
    print("TESTING CORRECTED LOGIC")
    print("=" * 70)
    
    buy_threshold = 0.02
    sell_threshold = -0.02
    
    test_cases = [
        (0.05, "BUY"),
        (0.03, "BUY"),
        (0.02, "BUY"),      # Boundary
        (0.015, "HOLD"),
        (0.0, "HOLD"),
        (-0.015, "HOLD"),
        (-0.02, "SELL"),    # Boundary
        (-0.03, "SELL"),
    ]
    
    df = pd.DataFrame({
        'Future_5D_Return': [tc[0] for tc in test_cases]
    })
    
    # Corrected logic
    df['Signal_Label'] = pd.cut(
        df['Future_5D_Return'],
        bins=[-999, sell_threshold, buy_threshold, 999],
        labels=["SELL", "HOLD", "BUY"],
        right=False
    )
    
    print(f"\n{'Future Return':<15} {'Expected':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 50)
    
    all_passed = True
    for i, (future_return, expected_signal) in enumerate(test_cases):
        actual_signal = df.iloc[i]['Signal_Label']
        status = "PASS" if actual_signal == expected_signal else "FAIL"
        
        if actual_signal != expected_signal:
            all_passed = False
        
        print(f"{future_return*100:>6.1f}%{'':<8} {expected_signal:<10} {actual_signal:<10} {status:<10}")
    
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL TESTS PASSED with corrected logic!")
    else:
        print("TESTS STILL FAILING - Further investigation needed")
    print("=" * 70)
    
    return all_passed

if __name__ == "__main__":
    analyze_pd_cut_behavior()
    success = test_correct_logic()
    sys.exit(0 if success else 1)
