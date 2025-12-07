import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(__file__))

symbols = ["AAPL", "NYKAA.NS"]

for symbol in symbols:
    print(f"\n{'='*60}")
    print(f"LABEL DISTRIBUTION: {symbol}")
    print(f"{'='*60}")
    
    try:
        # Check processed data
        df = pd.read_parquet(f"data/processed/{symbol}_features.parquet")
        
        if 'Signal_Label' in df.columns:
            print(f"\nTotal samples: {len(df)}")
            print(f"\nLabel counts:")
            print(df['Signal_Label'].value_counts())
            print(f"\nLabel percentages:")
            print(df['Signal_Label'].value_counts(normalize=True) * 100)
            
            # Check Future_5D_Return distribution
            if 'Future_5D_Return' in df.columns:
                print(f"\nFuture_5D_Return statistics:")
                print(df['Future_5D_Return'].describe())
                print(f"\nReturns < -2%: {(df['Future_5D_Return'] <= -0.02).sum()} ({(df['Future_5D_Return'] <= -0.02).sum()/len(df)*100:.1f}%)")
                print(f"Returns >= +2%: {(df['Future_5D_Return'] >= 0.02).sum()} ({(df['Future_5D_Return'] >= 0.02).sum()/len(df)*100:.1f}%)")
        else:
            print("Signal_Label column not found")
    except Exception as e:
        print(f"Error: {e}")
