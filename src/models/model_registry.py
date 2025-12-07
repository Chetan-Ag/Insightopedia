import os
import json
import joblib
import hashlib
import pickle
from datetime import datetime
from src.utils.paths import ensure_dir
from src.utils.logger import get_logger
from configs.settings import DATA_DIR

logger = get_logger(__name__)


def get_model_dir(symbol: str, model_type: str) -> str:
    """
    Returns the folder path where models for a symbol + type live.

    Args:
        symbol (str): Stock symbol, e.g., 'AAPL'.
        model_type (str): Model type, e.g., 'classification'.

    Returns:
        str: Path like 'data/models/AAPL/classification/'.
    """
    return os.path.join(DATA_DIR, "models", symbol, model_type)


def generate_version() -> str:
    """
    Returns timestamp-based version strings.

    Returns:
        str: Version string like '20251204T135522Z'.
    """
    return datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")


def validate_metadata(metadata: dict):
    """
    Ensures metadata JSON contains required fields.

    Args:
        metadata (dict): Metadata dictionary.

    Raises:
        ValueError: If required fields are missing.
    """
    required_fields = [
        "symbol",
        "model_type",
        "version",
        "trained_at",
        "metrics",
        "hyperparameters",
        "feature_columns",
        "feature_hash",
        "preprocessor_path",
        "pipeline",
        "model_size_mb",
        "model_hash",
        "schema_version"
    ]
    for field in required_fields:
        if field not in metadata:
            raise ValueError(f"Missing required metadata field: {field}")
    logger.info("Metadata validation passed.")


def save_model(model, metadata: dict, symbol: str, model_type: str, version: str = None):
    """
    Saves the model and metadata to the registry.

    Args:
        model: Trained ML model object.
        metadata (dict): Metadata dictionary.
        symbol (str): Stock symbol.
        model_type (str): Model type.
        version (str, optional): Version string. If None, generates new one.
    """
    if version is None:
        version = generate_version()
    dir_path = os.path.join(get_model_dir(symbol, model_type), version)
    ensure_dir(dir_path)
    # Compute model hash and size
    model_bytes = pickle.dumps(model)
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    model_path = os.path.join(dir_path, "model.pkl")
    joblib.dump(model, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    # Add to metadata
    metadata["model_size_mb"] = round(model_size_mb, 2)
    metadata["model_hash"] = model_hash
    metadata["schema_version"] = 1
    validate_metadata(metadata)
    metadata_path = os.path.join(dir_path, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Model saved: {symbol}/{model_type}/{version}")


def upgrade_metadata(metadata: dict) -> dict:
    """
    Upgrades metadata to the latest schema version if needed.

    Args:
        metadata (dict): Metadata dictionary.

    Returns:
        dict: Upgraded metadata.
    """
    schema_version = metadata.get("schema_version", 1)
    if schema_version == 1:
        # Already latest
        pass
    # Add future upgrades here, e.g., if schema_version < 2: upgrade logic
    metadata["schema_version"] = 1  # Update to latest
    return metadata


def load_model(symbol: str, model_type: str, version: str = None):
    """
    Loads the model and metadata from the registry.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.
        version (str, optional): Specific version. If None, loads latest.

    Returns:
        tuple: (model, metadata)
    """
    if version is None:
        version = get_latest_version(symbol, model_type)
    dir_path = os.path.join(get_model_dir(symbol, model_type), version)
    model_path = os.path.join(dir_path, "model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    metadata_path = os.path.join(dir_path, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    with open(metadata_path) as f:
        metadata = json.load(f)
    # Upgrade metadata if needed
    metadata = upgrade_metadata(metadata)
    # Verify checksum
    model_bytes = pickle.dumps(model)
    computed_hash = hashlib.sha256(model_bytes).hexdigest()
    if metadata.get("model_hash") != computed_hash:
        logger.warning(f"Model hash mismatch for {symbol}/{model_type}/{version}! Possible corruption.")
    logger.info(f"Model loaded: {symbol}/{model_type}/{version}")
    return model, metadata


def list_versions(symbol: str, model_type: str) -> list:
    """
    Returns available versions for a symbol and model type.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.

    Returns:
        list: Sorted list of version strings.
    """
    dir_path = get_model_dir(symbol, model_type)
    if not os.path.exists(dir_path):
        return []
    return sorted(os.listdir(dir_path))


def get_latest_version(symbol: str, model_type: str) -> str:
    """
    Returns the most recent version folder based on timestamp.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.

    Returns:
        str: Latest version string.

    Raises:
        ValueError: If no versions found.
    """
    versions = list_versions(symbol, model_type)
    if not versions:
        raise ValueError(f"No versions found for {symbol}/{model_type}")
    return max(versions)


def mark_best_version(symbol: str, model_type: str, version: str):
    """
    Marks a version as the best for a symbol and model type.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.
        version (str): Version to mark as best.
    """
    dir_path = get_model_dir(symbol, model_type)
    best_path = os.path.join(dir_path, "best.txt")
    with open(best_path, "w") as f:
        f.write(version)
    logger.info(f"Marked version {version} as best for {symbol}/{model_type}")


def get_best_version(symbol: str, model_type: str) -> str:
    """
    Returns the best version for a symbol and model type.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.

    Returns:
        str: Best version string.

    Raises:
        ValueError: If no best version marked.
    """
    dir_path = get_model_dir(symbol, model_type)
    best_path = os.path.join(dir_path, "best.txt")
    if not os.path.exists(best_path):
        raise ValueError(f"No best version marked for {symbol}/{model_type}")
    with open(best_path) as f:
        return f.read().strip()


def delete_version(symbol: str, model_type: str, version: str):
    """
    Deletes a specific version of a model.

    Args:
        symbol (str): Stock symbol.
        model_type (str): Model type.
        version (str): Version to delete.
    """
    dir_path = os.path.join(get_model_dir(symbol, model_type), version)
    if not os.path.exists(dir_path):
        raise ValueError(f"Version {version} does not exist for {symbol}/{model_type}")
    import shutil
    shutil.rmtree(dir_path)
    logger.info(f"Deleted version {version} for {symbol}/{model_type}")
