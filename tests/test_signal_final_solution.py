import pandas as pd
import numpy as np
import sys
sys.path.append('e:\\Projects\\Fintech\\Insightopedia')

def test_signal_classification_solutions():
    """Test different approaches to fix signal classification."""
    
    print("=" * 70)
    print("SIGNAL CLASSIFICATION: FINDING THE CORRECT SOLUTION")
    print("=" * 70)
    
    buy_threshold = 0.02
    sell_threshold = -0.02
    
    test_cases = [
        (0.05, "BUY"),
        (0.03, "BUY"),
        (0.02, "BUY"),      # Boundary: >= 2% should be BUY
        (0.015, "HOLD"),
        (0.0, "HOLD"),
        (-0.015, "HOLD"),
        (-0.02, "SELL"),    # Boundary: <= -2% should be SELL
        (-0.03, "SELL"),
    ]
    
    df = pd.DataFrame({
        'Future_5D_Return': [tc[0] for tc in test_cases]
    })
    
    # Solution 1: Use np.select (most explicit and clear)
    print("\nSOLUTION 1: Using np.select (Recommended)")
    print("-" * 70)
    
    conditions = [
        df['Future_5D_Return'] >= buy_threshold,
        df['Future_5D_Return'] <= sell_threshold
    ]
    choices = ['BUY', 'SELL']
    df['Signal_Solution1'] = np.select(conditions, choices, default='HOLD')
    
    print(f"{'Future Return':<15} {'Expected':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 50)
    
    all_passed_1 = True
    for i, (future_return, expected_signal) in enumerate(test_cases):
        actual_signal = df.iloc[i]['Signal_Solution1']
        status = "PASS" if actual_signal == expected_signal else "FAIL"
        
        if actual_signal != expected_signal:
            all_passed_1 = False
        
        print(f"{future_return*100:>6.1f}%{'':<8} {expected_signal:<10} {actual_signal:<10} {status:<10}")
    
    # Solution 2: Adjust bins slightly
    print("\n\nSOLUTION 2: Adjust bins with epsilon")
    print("-" * 70)
    
    epsilon = 1e-10
    df['Signal_Solution2'] = pd.cut(
        df['Future_5D_Return'],
        bins=[-999, sell_threshold - epsilon, buy_threshold - epsilon, 999],
        labels=["SELL", "HOLD", "BUY"]
    )
    
    print(f"{'Future Return':<15} {'Expected':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 50)
    
    all_passed_2 = True
    for i, (future_return, expected_signal) in enumerate(test_cases):
        actual_signal = df.iloc[i]['Signal_Solution2']
        status = "PASS" if actual_signal == expected_signal else "FAIL"
        
        if actual_signal != expected_signal:
            all_passed_2 = False
        
        print(f"{future_return*100:>6.1f}%{'':<8} {expected_signal:<10} {actual_signal:<10} {status:<10}")
    
    # Solution 3: Manual conditions
    print("\n\nSOLUTION 3: Manual if-else conditions")
    print("-" * 70)
    
    def classify_signal(return_val, buy_th, sell_th):
        if return_val >= buy_th:
            return "BUY"
        elif return_val <= sell_th:
            return "SELL"
        else:
            return "HOLD"
    
    df['Signal_Solution3'] = df['Future_5D_Return'].apply(
        lambda x: classify_signal(x, buy_threshold, sell_threshold)
    )
    
    print(f"{'Future Return':<15} {'Expected':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 50)
    
    all_passed_3 = True
    for i, (future_return, expected_signal) in enumerate(test_cases):
        actual_signal = df.iloc[i]['Signal_Solution3']
        status = "PASS" if actual_signal == expected_signal else "FAIL"
        
        if actual_signal != expected_signal:
            all_passed_3 = False
        
        print(f"{future_return*100:>6.1f}%{'':<8} {expected_signal:<10} {actual_signal:<10} {status:<10}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY:")
    print("-" * 70)
    print(f"Solution 1 (np.select):        {'PASS' if all_passed_1 else 'FAIL'}")
    print(f"Solution 2 (adjusted bins):    {'PASS' if all_passed_2 else 'FAIL'}")
    print(f"Solution 3 (manual if-else):   {'PASS' if all_passed_3 else 'FAIL'}")
    print("=" * 70)
    
    print("\nRECOMMENDATION:")
    print("-" * 70)
    print("Use Solution 1 (np.select) because:")
    print("  1. Most explicit and readable")
    print("  2. Clearly shows the logic: >= buy_threshold -> BUY")
    print("  3. No ambiguity with interval boundaries")
    print("  4. Easy to maintain and understand")
    print("=" * 70)
    
    return all_passed_1

if __name__ == "__main__":
    success = test_signal_classification_solutions()
    sys.exit(0 if success else 1)
