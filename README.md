# Insightopedia

A fintech machine learning platform for stock market analysis and prediction.

## Features

- Stock data fetching and processing
- Technical indicator calculation
- Machine learning models for price prediction
- Interactive Streamlit dashboard
- Backtesting capabilities

## Project Structure

```
Insightopedia/
├── configs/          # Configuration files
├── dashboard/        # Streamlit dashboard application
├── data/            # Stock data (CSV/Parquet files)
├── docs/            # Documentation
├── logs/            # Application logs
├── src/             # Source code
│   ├── data/        # Data fetching and processing
│   ├── features/    # Feature engineering
│   ├── labels/      # Label generation
│   ├── models/      # ML models
│   ├── scripts/     # Utility scripts
│   └── utils/       # Helper utilities
└── tests/           # Test files
```

## Installation

```bash
pip install -r tests/requirements.txt
```

## Usage

### Run Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```

### Train Models
```bash
python tests/run_training.py
```

## Documentation

See the `docs/` folder for detailed documentation:
- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Models Explained](docs/MODELS_EXPLAINED.md)
- [Technical Indicators](docs/TECHNICAL_INDICATORS.md)
- [Trading Strategy](docs/TRADING_STRATEGY.md)

## License

MIT
