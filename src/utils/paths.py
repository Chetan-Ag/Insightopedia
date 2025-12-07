import os

def ensure_dir(path: str):
    """Ensure directory exists, including parents."""
    os.makedirs(path, exist_ok=True)
