import os
import joblib
import pandas as pd
import numpy as np
import hashlib
import warnings
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.utils.paths import ensure_dir
from src.utils.logger import get_logger
from configs.settings import DATA_DIR

logger = get_logger(__name__)


class OutlierClipper:
    """
    Custom transformer to clip outliers at 6 standard deviations.
    """

    def __init__(self, threshold=6.0):
        self.threshold = threshold
        self.means_ = None
        self.stds_ = None

    def fit(self, X, y=None):
        self.means_ = np.mean(X, axis=0)
        self.stds_ = np.std(X, axis=0)
        return self

    def transform(self, X):
        X_clipped = X.copy()
        for i in range(X.shape[1]):
            lower = self.means_[i] - self.threshold * self.stds_[i]
            upper = self.means_[i] + self.threshold * self.stds_[i]
            X_clipped[:, i] = np.clip(X_clipped[:, i], lower, upper)
        return X_clipped


class Preprocessor:
    """
    Production-ready preprocessor for trading ML features.

    Ensures clean, numeric, scaled features with fixed column order.
    Supports fit/transform/save/load cycle for training and inference consistency.
    """

    def __init__(self, feature_columns=None, strategy="median"):
        """
        Initialize the preprocessor.

        Args:
            feature_columns (list): List of feature column names to process.
            strategy (str): Imputation strategy ('median' recommended for robustness).
        """
        self.feature_columns = feature_columns
        self.strategy = strategy
        self.pipeline = None
        self._is_fitted = False
        self._feature_hash = None  # Hash for integrity check

    def fit(self, X):
        """
        Fit the preprocessor on training data.

        Args:
            X (pd.DataFrame): Training features.

        Returns:
            self: Fitted preprocessor.
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")

        if self.feature_columns is None:
            self.feature_columns = list(X.columns)
            logger.info(f"Feature columns auto-detected: {self.feature_columns}")
        else:
            missing_cols = set(self.feature_columns) - set(X.columns)
            if missing_cols:
                raise ValueError(f"Missing columns in input data: {missing_cols}")

        # Create pipeline: impute -> clip outliers -> scale
        self.pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy=self.strategy)),
            ('clipper', OutlierClipper()),
            ('scaler', StandardScaler())
        ])

        # Fit on the specified columns
        self.pipeline.fit(X[self.feature_columns])
        self._is_fitted = True
        # Compute hash for integrity check
        self._feature_hash = hashlib.md5(str(sorted(self.feature_columns)).encode()).hexdigest()
        logger.info(f"Preprocessor fitted on {len(self.feature_columns)} features with {self.strategy} imputation.")
        return self

    def transform(self, X):
        """
        Transform new data using fitted preprocessor.

        Args:
            X (pd.DataFrame): Input features.

        Returns:
            pd.DataFrame: Transformed features with same index and columns.
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming. Call fit() first.")

        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input X must be a pandas DataFrame.")

        missing_cols = set(self.feature_columns) - set(X.columns)
        if missing_cols:
            raise ValueError(f"Missing columns in input data: {missing_cols}")

        # Column drift detection: warn if extra columns
        extra_cols = set(X.columns) - set(self.feature_columns)
        if extra_cols:
            warnings.warn(f"Extra columns detected in input data: {extra_cols}. These will be ignored.")

        # NaN audit logging
        nan_count = X[self.feature_columns].isnull().sum().sum()
        if nan_count > 0:
            logger.warning(f"Imputing {nan_count} NaN values during transform.")

        # Transform
        X_transformed = self.pipeline.transform(X[self.feature_columns])

        # Return as DataFrame with original index and feature columns
        return pd.DataFrame(X_transformed, columns=self.feature_columns, index=X.index)

    def fit_transform(self, X):
        """
        Fit and transform in one step (convenient for training).

        Args:
            X (pd.DataFrame): Training features.

        Returns:
            pd.DataFrame: Transformed features.
        """
        return self.fit(X).transform(X)

    def save(self, path):
        """
        Save the fitted preprocessor to disk.

        Args:
            path (str): File path to save (relative to DATA_DIR if not absolute).
        """
        if not self._is_fitted:
            raise ValueError("Cannot save unfitted preprocessor.")

        full_path = path if os.path.isabs(path) else os.path.join(DATA_DIR, path)
        ensure_dir(os.path.dirname(full_path))

        data = {
            "feature_columns": self.feature_columns,
            "strategy": self.strategy,
            "pipeline": self.pipeline,
            "feature_hash": self._feature_hash
        }
        joblib.dump(data, full_path)
        logger.info(f"Preprocessor saved to {full_path}")

    @classmethod
    def load(cls, path):
        """
        Load a saved preprocessor from disk.

        Args:
            path (str): File path to load (relative to DATA_DIR if not absolute).

        Returns:
            Preprocessor: Loaded and ready-to-use preprocessor.
        """
        full_path = path if os.path.isabs(path) else os.path.join(DATA_DIR, path)

        data = joblib.load(full_path)
        instance = cls(feature_columns=data["feature_columns"], strategy=data["strategy"])
        instance.pipeline = data["pipeline"]
        instance._is_fitted = True
        instance._feature_hash = data.get("feature_hash")
        # Verify hash integrity
        current_hash = hashlib.md5(str(sorted(instance.feature_columns)).encode()).hexdigest()
        if instance._feature_hash and instance._feature_hash != current_hash:
            logger.warning("Feature columns hash mismatch. Preprocessor may be corrupted.")
        logger.info(f"Preprocessor loaded from {full_path}")
        return instance
