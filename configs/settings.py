# Global configuration settings
import os

# Use PROJECT_ROOT env var if set (for Streamlit), otherwise use relative path
PROJECT_ROOT = os.environ.get('PROJECT_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data/") if 'PROJECT_ROOT' in os.environ else "data/"
DEFAULT_PERIOD = "5y"
DEFAULT_INTERVAL = "1d"
PARQUET_ENGINE = "pyarrow"

# Data validation settings
MIN_TRAINING_ROWS = 200
MIN_PROCESSED_ROWS = 100

# API settings
MAX_RETRIES = 3
RETRY_DELAY = 5
API_TIMEOUT = 30

# Feature engineering settings
MAX_DATA_LOSS_PERCENT = 50  # Maximum acceptable data loss percentage
FORWARD_FILL_THRESHOLD = 21  # Days to forward fill for future returns
