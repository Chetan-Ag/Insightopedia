import sys
sys.path.insert(0, '.')
import pandas as pd
import os
from configs.settings import DATA_DIR
from src.features.feature_builder import build_features
from src.labels.label_builder import build_labels
from src.models.trainer import train_all_models

def main():
    print('=== GOOGL PIPELINE TEST ===')
    
    # Load GOOGL data
    print('Loading GOOGL data...')
    df = pd.read_parquet('data/GOOGL.parquet')
    print(f'Loaded: {df.shape}')
    
    # Build features and labels
    print('Building features...')
    features_df = build_features(df, symbol='GOOGL', cache=False)
    print(f'Features: {features_df.shape}')
    
    print('Building labels...')
    labeled_df = build_labels(features_df)
    print(f'Final dataset: {labeled_df.shape}')
    
    # Save processed data
    print('Saving processed data...')
    os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
    output_path = os.path.join(DATA_DIR, 'processed', 'GOOGL_features.parquet')
    labeled_df.to_parquet(output_path, engine='pyarrow', index=True)
    print('Processed data saved')
    
    # Train models
    print('Training models...')
    train_all_models('GOOGL')
    print('=== GOOGL PIPELINE COMPLETE ===')

if __name__ == '__main__':
    main()