import pandas as pd

# Load raw AAPL data
df = pd.read_parquet("data/AAPL.parquet")

# Calculate raw 5D returns WITHOUT clipping
raw_returns = (df["Close"].shift(-5) / df["Close"] - 1)

print("RAW 5D RETURNS (NO CLIPPING):")
print(f"Min: {raw_returns.min():.4f} ({raw_returns.min()*100:.2f}%)")
print(f"Max: {raw_returns.max():.4f} ({raw_returns.max()*100:.2f}%)")
print(f"Mean: {raw_returns.mean():.4f}")
print(f"\nReturns < -2%: {(raw_returns <= -0.02).sum()} ({(raw_returns <= -0.02).sum()/len(raw_returns)*100:.1f}%)")
print(f"Returns >= +2%: {(raw_returns >= 0.02).sum()} ({(raw_returns >= 0.02).sum()/len(raw_returns)*100:.1f}%)")
print(f"\nDistribution:")
print(raw_returns.describe())
