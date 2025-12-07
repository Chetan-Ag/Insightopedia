import sys
sys.path.insert(0, '.')
from src.data.fetcher import fetch_stock
from src.data.validator import validate_price_data
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels

def test_fixed_pipeline():
    print('=== TESTING FIXED PIPELINE WITH MSFT ===')
    
    try:
        # Test fetcher improvements
        print('1. Testing improved fetcher...')
        df = fetch_stock('MSFT')
        print(f'   Fetched: {df.shape if df is not None else None}')
        
        # Test validator improvements  
        print('2. Testing improved validator...')
        is_valid, msg = validate_price_data(df)
        print(f'   Valid: {is_valid} - {msg}')
        
        # Test feature builder improvements
        print('3. Testing improved feature builder...')
        features_df = build_features(df, symbol='MSFT', cache=False)
        print(f'   Features: {features_df.shape}')
        
        # Test label builder improvements
        print('4. Testing improved label builder...')
        labeled_df = build_labels(features_df)
        print(f'   Final: {labeled_df.shape}')
        
        # Calculate overall data retention
        original_rows = df.shape[0]
        final_rows = labeled_df.shape[0]
        retention_percent = (final_rows / original_rows) * 100
        print(f'   Data retention: {retention_percent:.1f}% ({final_rows}/{original_rows})')
        
        print('=== FIXED PIPELINE TEST COMPLETE ===')
        return True
        
    except Exception as e:
        print(f'Pipeline test failed: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    test_fixed_pipeline()