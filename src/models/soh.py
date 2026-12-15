"""Per-cycle State of Health (SoH) estimators with conformal/quantile uncertainty."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eval.splits import leave_one_cell_out_splits
from src.features.cycle_features import FEATURE_COLUMNS


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile at level (1 - alpha)."""
    valid = scores[np.isfinite(scores)]
    n = valid.size
    if n == 0:
        return 0.0
    level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(valid, level, method="higher") if hasattr(np, "quantile") else np.percentile(valid, 100.0 * level))


class BaseSoHEstimator(ABC):
    """Common interface for causal per-cycle SoH estimators."""

    model_name: str = "base"

    def __init__(self, feature_cols: list[str] | None = None, conformal_alpha: float = 0.10) -> None:
        self.feature_cols = list(feature_cols or FEATURE_COLUMNS)
        self.conformal_alpha = float(conformal_alpha)
        self.is_fitted: bool = False

    @abstractmethod
    def _fit_point_and_bounds(
        self, X: np.ndarray, y: np.ndarray
    ) -> None:
        """Fit underlying model on training array (no test data)."""

    @abstractmethod
    def _predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point_pred, raw_low, raw_high) before conformal offset."""

    def fit(self, train_df: pd.DataFrame, target_col: str = "soh_pct") -> "BaseSoHEstimator":
        """Fit estimator and calibrate conformal interval strictly on training cells."""
        usable = train_df[
            (train_df["soh_feature_status"] == "available") & np.isfinite(train_df[target_col])
        ].copy()
        if usable.empty:
            raise ValueError("No usable training cycles with valid features and target.")

        X_all = usable[self.feature_cols].to_numpy(dtype=float)
        y_all = usable[target_col].to_numpy(dtype=float)

        # Calibrate uncertainty using inner cell-level splits when >= 2 training cells exist
        unique_cells = usable["cell_id"].astype(str).nunique()
        cal_scores: list[np.ndarray] = []
        if unique_cells >= 2:
            for tr_idx, cal_idx, _ in leave_one_cell_out_splits(usable):
                clone = self._fresh_clone()
                clone._fit_point_and_bounds(X_all[tr_idx], y_all[tr_idx])
                p_cal, lo_cal, hi_cal = clone._predict_raw(X_all[cal_idx])
                cal_scores.append(self._nonconformity_scores(y_all[cal_idx], p_cal, lo_cal, hi_cal))

        self._fit_point_and_bounds(X_all, y_all)
        if cal_scores:
            scores = np.concatenate(cal_scores)
            self._conformal_margin = _conformal_quantile(scores, self.conformal_alpha)
        else:
            p_tr, lo_tr, hi_tr = self._predict_raw(X_all)
            self._conformal_margin = _conformal_quantile(
                self._nonconformity_scores(y_all, p_tr, lo_tr, hi_tr), self.conformal_alpha
            )

        self.is_fitted = True
        return self

    @abstractmethod
    def _fresh_clone(self) -> "BaseSoHEstimator":
        """Create an unfitted copy with identical hyperparameters."""

    @abstractmethod
    def _nonconformity_scores(
        self, y: np.ndarray, pred: np.ndarray, raw_lo: np.ndarray, raw_hi: np.ndarray
    ) -> np.ndarray:
        """Compute nonconformity scores on calibration residuals."""

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict SoH and uncertainty interval; emit `unavailable` on bad/missing cycles."""
        if not self.is_fitted:
            raise RuntimeError(f"{self.model_name} must be fitted before calling predict().")

        out = pd.DataFrame(index=df.index)
        out["cell_id"] = df["cell_id"].astype(str)
        out["cycle"] = df["cycle"].astype(int)
        out["model_name"] = self.model_name

        avail_mask = (df["soh_feature_status"] == "available").to_numpy(dtype=bool)
        # Require at least half of feature columns finite for a valid inference
        X_df = df[self.feature_cols]
        finite_frac = np.isfinite(X_df.to_numpy(dtype=float)).mean(axis=1)
        valid_mask = avail_mask & (finite_frac >= 0.5)

        pred = np.full(len(df), np.nan, dtype=float)
        low = np.full(len(df), np.nan, dtype=float)
        high = np.full(len(df), np.nan, dtype=float)

        if valid_mask.any():
            X_val = X_df.iloc[valid_mask].to_numpy(dtype=float)
            p_val, lo_val, hi_val = self._predict_raw(X_val)
            pred[valid_mask] = p_val
            low[valid_mask] = np.clip(lo_val - self._conformal_margin, 0.0, 110.0)
            high[valid_mask] = np.clip(hi_val + self._conformal_margin, 0.0, 110.0)

        out["soh_status"] = np.where(valid_mask, "available", "unavailable")
        out["soh_pred_pct"] = pred
        out["soh_low_pct"] = low
        out["soh_high_pct"] = high
        out["soh_uncertainty_width_pct"] = high - low
        return out


class RidgeSoHEstimator(BaseSoHEstimator):
    """Standardized Ridge regression with inner-cell split-conformal intervals."""

    model_name = "ridge"

    def __init__(
        self,
        alphas: list[float] | None = None,
        feature_cols: list[str] | None = None,
        conformal_alpha: float = 0.10,
    ) -> None:
        super().__init__(feature_cols=feature_cols, conformal_alpha=conformal_alpha)
        self.alphas = list(alphas or [0.01, 0.1, 1.0, 10.0, 50.0, 100.0])
        self._pipeline: Pipeline | None = None
        self._conformal_margin: float = 0.0

    def _fresh_clone(self) -> "RidgeSoHEstimator":
        return RidgeSoHEstimator(
            alphas=self.alphas,
            feature_cols=self.feature_cols,
            conformal_alpha=self.conformal_alpha,
        )

    def _fit_point_and_bounds(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=self.alphas)),
            ]
        )
        self._pipeline.fit(X, y)

    def _predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._pipeline is not None
        p = self._pipeline.predict(X)
        return p, p.copy(), p.copy()

    def _nonconformity_scores(
        self, y: np.ndarray, pred: np.ndarray, raw_lo: np.ndarray, raw_hi: np.ndarray
    ) -> np.ndarray:
        return np.abs(y - pred)


class LightGBMSoHEstimator(BaseSoHEstimator):
    """LightGBM point + quantile models with Conformalized Quantile Regression (CQR)."""

    model_name = "lightgbm"

    def __init__(
        self,
        lgb_params: dict[str, Any] | None = None,
        quantile_low: float = 0.05,
        quantile_high: float = 0.95,
        feature_cols: list[str] | None = None,
        conformal_alpha: float = 0.10,
    ) -> None:
        super().__init__(feature_cols=feature_cols, conformal_alpha=conformal_alpha)
        self.lgb_params = dict(
            lgb_params
            or {
                "n_estimators": 120,
                "learning_rate": 0.05,
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "random_state": 42,
            }
        )
        self.quantile_low = float(quantile_low)
        self.quantile_high = float(quantile_high)
        self._imputer: SimpleImputer | None = None
        self._point_model: LGBMRegressor | None = None
        self._low_model: LGBMRegressor | None = None
        self._high_model: LGBMRegressor | None = None
        self._conformal_margin: float = 0.0

    def _fresh_clone(self) -> "LightGBMSoHEstimator":
        return LightGBMSoHEstimator(
            lgb_params=self.lgb_params,
            quantile_low=self.quantile_low,
            quantile_high=self.quantile_high,
            feature_cols=self.feature_cols,
            conformal_alpha=self.conformal_alpha,
        )

    def _fit_point_and_bounds(self, X: np.ndarray, y: np.ndarray) -> None:
        self._imputer = SimpleImputer(strategy="median")
        X_imp = self._imputer.fit_transform(X)
        common = {**self.lgb_params, "verbosity": -1}

        self._point_model = LGBMRegressor(objective="regression_l1", **common)
        self._low_model = LGBMRegressor(objective="quantile", alpha=self.quantile_low, **common)
        self._high_model = LGBMRegressor(objective="quantile", alpha=self.quantile_high, **common)

        self._point_model.fit(X_imp, y)
        self._low_model.fit(X_imp, y)
        self._high_model.fit(X_imp, y)

    def _predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._imputer is not None
        assert self._point_model is not None and self._low_model is not None and self._high_model is not None
        X_imp = self._imputer.transform(X)
        p = self._point_model.predict(X_imp)
        lo = self._low_model.predict(X_imp)
        hi = self._high_model.predict(X_imp)
        # Enforce non-crossing bounds
        lo_clean = np.minimum(lo, p)
        hi_clean = np.maximum(hi, p)
        return p, lo_clean, hi_clean

    def _nonconformity_scores(
        self, y: np.ndarray, pred: np.ndarray, raw_lo: np.ndarray, raw_hi: np.ndarray
    ) -> np.ndarray:
        # Romano et al. CQR score: positive when y falls outside [raw_lo, raw_hi]
        return np.maximum(raw_lo - y, y - raw_hi)
