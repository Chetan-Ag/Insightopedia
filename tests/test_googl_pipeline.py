import sys
sys.path.insert(0, '.')
from src.data.fetcher import fetch_stock
from src.data.validator import validate_price_data
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels
from src.models.trainer import train_all_models
import os
from configs.settings import DATA_DIR

def test_googl_pipeline():
    print('=== TESTING GOOGL PIPELINE ===')
    
    try:
        # 1. Fetch Data
        print('1. Fetching GOOGL data...')
        df = fetch_stock('GOOGL')
        print(f'   ✅ Fetched: {df.shape}')
        
        # 2. Validate Data  
        print('2. Validating data...')
        is_valid, msg = validate_price_data(df)
        print(f'   ✅ Valid: {is_valid} - {msg}')
        
        # 3. Build Features
        print('3. Building features...')
        features_df = build_features(df, symbol='GOOGL', cache=False)
        print(f'   ✅ Features: {features_df.shape}')
        
        # 4. Build Labels
        print('4. Building labels...')
        labeled_df = build_labels(features_df)
        print(f'   ✅ Labels: {labeled_df.shape}')
        
        # 5. Save processed data
        print('5. Saving processed data...')
        os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
        output_path = os.path.join(DATA_DIR, 'processed', 'GOOGL_features.parquet')
        labeled_df.to_parquet(output_path, engine='pyarrow', index=True)
        print(f'   ✅ Saved: {output_path}')
        
        # 6. Train Models
        print('6. Training models...')
        train_all_models('GOOGL')
        print('   ✅ Models trained and saved to registry')
        
        print('=== ✅ GOOGL PIPELINE COMPLETE ===')
        return True
        
    except Exception as e:
        print(f'❌ Pipeline failed: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    test_googl_pipeline()