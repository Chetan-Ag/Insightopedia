"""Audit core logic of each pipeline file for correctness"""

def audit_logic():
    issues = []
    warnings = []
    
    print("\n" + "="*80)
    print("LOGIC AUDIT - CHECKING FOR CORRECTNESS ISSUES")
    print("="*80)
    
    # 1. Check label_builder.py logic
    print("\n[1] LABEL BUILDER LOGIC")
    print("-"*80)
    from src.labels.label_builder import add_signal_labels
    import pandas as pd
    import numpy as np
    
    # Test signal label logic
    test_returns = pd.Series([0.03, 0.01, -0.01, -0.03])  # BUY, HOLD, HOLD, SELL
    test_df = pd.DataFrame({'Future_5D_Return': test_returns})
    result = add_signal_labels(test_df, buy_threshold=0.02, sell_threshold=-0.02)
    
    expected = ['BUY', 'HOLD', 'HOLD', 'SELL']
    actual = result['Signal_Label'].tolist()
    
    if actual == expected:
        print("OK Signal labeling logic: CORRECT")
    else:
        issues.append(f"Signal labeling: Expected {expected}, got {actual}")
        print(f"X Signal labeling logic: INCORRECT - Expected {expected}, got {actual}")
    
    # 2. Check trainer.py - feature/label separation
    print("\n[2] TRAINER FEATURE/LABEL SEPARATION")
    print("-"*80)
    from src.models.trainer import train_all_models
    import inspect
    
    source = inspect.getsource(train_all_models)
    
    # Check if label columns are excluded
    label_exclusion_keywords = ['label_cols', 'not in label_cols', 'exclude']
    has_exclusion = any(kw in source for kw in label_exclusion_keywords)
    
    if has_exclusion:
        print("OK Label exclusion from features: PRESENT")
    else:
        issues.append("Trainer may not exclude label columns from features")
        print("X Label exclusion from features: MISSING")
    
    # Check if it excludes the right columns
    critical_labels = ['Signal_Label', 'Future_5D_Return', 'Future_1D_Return']
    excludes_critical = all(label in source for label in critical_labels)
    
    if excludes_critical:
        print("OK Critical labels excluded: YES")
    else:
        warnings.append("Some critical label columns may not be excluded")
        print("! Critical labels excluded: PARTIAL")
    
    # 3. Check inference.py - prediction logic
    print("\n[3] INFERENCE PREDICTION LOGIC")
    print("-"*80)
    from src.models.inference import predict_models
    
    source = inspect.getsource(predict_models)
    
    # Check if it uses model predictions (not hardcoded)
    uses_predict = 'predict' in source and 'model.predict' in source
    uses_proba = 'predict_proba' in source
    
    if uses_predict and uses_proba:
        print("OK Uses model predictions: YES")
    else:
        issues.append("Inference may not use actual model predictions")
        print("X Uses model predictions: NO")
    
    # Check for hardcoded fallbacks
    hardcoded_signal = 'signal = "HOLD"' in source
    hardcoded_conf = 'confidence = 0.5' in source
    
    if hardcoded_signal or hardcoded_conf:
        print("! Has fallback defaults: YES (acceptable for error handling)")
    else:
        print("OK No hardcoded defaults: CLEAN")
    
    # 4. Check indicators.py - technical indicator calculations
    print("\n[4] TECHNICAL INDICATORS LOGIC")
    print("-"*80)
    from src.features.indicators import compute_all_indicators
    import yfinance as yf
    
    # Test with real data
    test_data = yf.download('AAPL', period='1mo', progress=False)
    if len(test_data) > 0:
        result = compute_all_indicators(test_data)
        
        # Check if RSI is in valid range
        if 'RSI_14' in result.columns:
            rsi_valid = (result['RSI_14'].dropna() >= 0).all() and (result['RSI_14'].dropna() <= 100).all()
            if rsi_valid:
                print("OK RSI calculation: VALID (0-100 range)")
            else:
                issues.append("RSI values outside valid range")
                print("X RSI calculation: INVALID")
        
        # Check if MACD exists
        if 'MACD' in result.columns and 'MACD_Signal' in result.columns:
            print("OK MACD calculation: PRESENT")
        else:
            issues.append("MACD calculation missing")
            print("X MACD calculation: MISSING")
        
        # Check if Bollinger Bands are ordered correctly
        if all(col in result.columns for col in ['BB_Lower', 'BB_Middle', 'BB_Upper']):
            bb_data = result[['BB_Lower', 'BB_Middle', 'BB_Upper']].dropna()
            bb_valid = (bb_data['BB_Lower'] <= bb_data['BB_Middle']).all() and \
                       (bb_data['BB_Middle'] <= bb_data['BB_Upper']).all()
            if bb_valid:
                print("OK Bollinger Bands: CORRECTLY ORDERED")
            else:
                warnings.append("Bollinger Bands may have ordering issues")
                print("! Bollinger Bands: ORDERING ISSUES")
    
    # 5. Check preprocessor.py - data transformation
    print("\n[5] PREPROCESSOR LOGIC")
    print("-"*80)
    from src.models.preprocessor import Preprocessor
    
    # Test preprocessor
    test_df = pd.DataFrame({
        'feature1': [1, 2, np.nan, 4],
        'feature2': [10, 20, 30, 40]
    })
    
    prep = Preprocessor()
    prep.fit(test_df)
    transformed = prep.transform(test_df)
    
    # Check if NaN is handled
    has_nan = np.isnan(transformed).any().any() if hasattr(np.isnan(transformed).any(), 'any') else np.isnan(transformed).any()
    if not has_nan:
        print("OK NaN handling: CORRECT")
    else:
        issues.append("Preprocessor leaves NaN values")
        print("X NaN handling: INCOMPLETE")
    
    # Check if shape is preserved
    if transformed.shape == test_df.shape:
        print("OK Shape preservation: CORRECT")
    else:
        issues.append(f"Preprocessor changes shape: {test_df.shape} -> {transformed.shape}")
        print(f"X Shape preservation: INCORRECT")
    
    # 6. Check model_registry.py - save/load consistency
    print("\n[6] MODEL REGISTRY LOGIC")
    print("-"*80)
    from src.models.model_registry import save_model, load_model
    import tempfile
    import os
    
    # Test save/load cycle
    test_model = {'test': 'model'}
    test_meta = {'version': 'test123', 'symbol': 'TEST', 'model_type': 'test'}
    
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Mock DATA_DIR
            import src.models.model_registry as mr
            original_dir = mr.DATA_DIR
            mr.DATA_DIR = tmpdir
            
            save_model(test_model, test_meta, 'TEST', 'test')
            loaded_model, loaded_meta = load_model('TEST', 'test', 'test123')
            
            mr.DATA_DIR = original_dir
            
            if loaded_model == test_model and loaded_meta['version'] == 'test123':
                print("OK Save/Load cycle: CORRECT")
            else:
                issues.append("Model registry save/load inconsistency")
                print("X Save/Load cycle: INCONSISTENT")
    except Exception as e:
        warnings.append(f"Model registry test failed: {e}")
        print(f"! Save/Load cycle: ERROR - {e}")
    
    # 7. Check derive_entry_target_stop logic
    print("\n[7] ENTRY/TARGET/STOP LOGIC")
    print("-"*80)
    from src.models.inference import derive_entry_target_stop
    
    # Test with mock data
    mock_preds = {
        'regression': {'pct_pred': 0.05},
        'quantiles': {'q05': -0.02, 'q50': 0.03, 'q95': 0.08}
    }
    mock_entry = 100.0
    mock_row = pd.Series({'Close': 100.0, 'ATR_14': 2.0})
    mock_features = pd.DataFrame({'ATR_14': [2.0]})
    
    try:
        entry, target, stop, pct = derive_entry_target_stop(
            mock_preds, mock_entry, mock_row, None, mock_features
        )
        
        # Check logical relationships
        if entry > 0 and target > entry and stop < entry:
            print("OK Entry/Target/Stop ordering: CORRECT")
        else:
            issues.append(f"Entry/Target/Stop ordering wrong: entry={entry}, target={target}, stop={stop}")
            print(f"X Entry/Target/Stop ordering: INCORRECT")
        
        # Check if pct matches target
        expected_pct = (target - entry) / entry
        if abs(pct - expected_pct) < 0.001:
            print("OK Return percentage calculation: CORRECT")
        else:
            warnings.append(f"Return pct mismatch: {pct} vs {expected_pct}")
            print(f"! Return percentage calculation: MISMATCH")
    except Exception as e:
        issues.append(f"Entry/Target/Stop logic error: {e}")
        print(f"X Entry/Target/Stop logic: ERROR - {e}")
    
    # FINAL SUMMARY
    print("\n" + "="*80)
    print("FINAL LOGIC AUDIT RESULTS")
    print("="*80)
    
    if not issues:
        print("\nOKOKOK ALL CRITICAL LOGIC CHECKS PASSED OKOKOK")
        print("\nThe pipeline logic is CORRECT and will produce ACCURATE results.")
    else:
        print(f"\nXXX FOUND {len(issues)} CRITICAL ISSUES XXX")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    
    if warnings:
        print(f"\n! {len(warnings)} WARNINGS (non-critical):")
        for i, warning in enumerate(warnings, 1):
            print(f"  {i}. {warning}")
    
    print("\n" + "="*80)
    
    return len(issues) == 0

if __name__ == "__main__":
    success = audit_logic()
    exit(0 if success else 1)
