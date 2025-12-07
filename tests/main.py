from src.data.fetcher import fetch_stock

if __name__ == "__main__":
    symbol = input("Enter stock symbol: ")
    fetch_stock(symbol)
