import sys
sys.path.insert(0, '.')
import pandas as pd
import os
from configs.settings import DATA_DIR
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels

def main():
    print('=== Creating processed AAPL dataset ===')
    
    # Load raw data
    print('Loading raw data...')
    df = pd.read_parquet('data/AAPL.parquet')
    print(f'Raw data shape: {df.shape}')
    
    # Build features
    print('Building features...')
    features_df = build_features(df, symbol='AAPL', cache=False)
    print(f'Features shape: {features_df.shape}')
    
    # Build labels
    print('Building labels...')
    labeled_df = build_labels(features_df)
    print(f'Labeled data shape: {labeled_df.shape}')
    
    # Check required columns
    required = ['Signal_Label', 'Future_5D_Return', 'Time_To_Target']
    missing = [col for col in required if col not in labeled_df.columns]
    print(f'Required columns present: {[col for col in required if col in labeled_df.columns]}')
    if missing:
        print(f'Missing columns: {missing}')
        return False
    
    # Save processed data
    print('Saving processed data...')
    os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
    output_path = os.path.join(DATA_DIR, 'processed', 'AAPL_features.parquet')
    labeled_df.to_parquet(output_path, engine='pyarrow', index=True)
    print(f'Saved to: {output_path}')
    print('=== Processed data creation complete ===')
    return True

if __name__ == '__main__':
    main()