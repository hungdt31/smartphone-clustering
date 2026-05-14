# steps/step2_preprocessor.py
# ============================================================
# BƯỚC 2: TIỀN XỬ LÝ
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from utils.logger import PipelineLogger


class Preprocessor:
    """
    Xử lý missing values, chọn features và chuẩn hóa dữ liệu.

    Chiến lược theo lý thuyết (slide 7-12):
    - Numerical (interval-scaled) → impute median → z-score
    - Binary                      → impute mode  → giữ nguyên 0/1
    - Categorical (brand, OS)     → loại khỏi X  → dùng để phân tích sau

    Attributes
    ----------
    scaler_          : StandardScaler đã fit
    feature_cols_    : list tên features đưa vào model
    numerical_cols_  : list cột numerical thực sự có trong df
    binary_cols_     : list cột binary thực sự có trong df
    X_scaled_        : DataFrame sau khi xử lý
    """

    # Danh sách mặc định — tự động lọc cột thực tế có trong df
    _NUMERICAL_CANDIDATES = [
        "price", "ram_capacity", "internal_memory", "battery_capacity",
        "processor_speed", "screen_size", "refresh_rate",
        "primary_camera_rear", "primary_camera_front",
        "num_rear_cameras", "num_cores", "rating", "fast_charging",
        "launch_year", "gpu_score", "cpu_score", "screen_to_body_ratio",
        "colors_available", "warranty_years", "bluetooth_version",
        "weight_g", "thickness_mm",
    ]
    _BINARY_CANDIDATES = [
        "has_5g", "has_nfc", "has_ir_blaster", "fast_charging_available",
        "dual_sim", "expandable_storage", "water_resistance",
        "wireless_charging", "fingerprint_sensor", "face_unlock",
    ]

    def __init__(self):
        self._logger        = PipelineLogger()
        self.scaler_        = StandardScaler()
        self.imp_median_    = SimpleImputer(strategy="median")
        self.imp_mode_      = SimpleImputer(strategy="most_frequent")
        self.feature_cols_  = []
        self.numerical_cols_= []
        self.binary_cols_   = []
        self.X_scaled_      = None

    # ----------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessor trên df và trả về X_scaled."""
        self._logger.section("BƯỚC 2: TIỀN XỬ LÝ")
        self._select_columns(df)
        if not self.feature_cols_:
            raise ValueError(
                "Không tìm thấy feature phù hợp để phân cụm. "
                f"Các cột hiện có: {list(df.columns)}"
            )
        X_raw    = self._impute(df)
        X_scaled = self._scale(X_raw)
        self.X_scaled_ = X_scaled
        self._logger.info(f"Output shape: {X_scaled.shape}")
        return X_scaled

    # ----------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụng preprocessor đã fit lên df mới (không fit lại)."""
        X_raw = df[self.feature_cols_].copy()
        if self.numerical_cols_:
            X_raw[self.numerical_cols_] = self.imp_median_.transform(
                X_raw[self.numerical_cols_]
            )
        if self.binary_cols_:
            X_raw[self.binary_cols_] = self.imp_mode_.transform(
                X_raw[self.binary_cols_]
            )
        X_scaled = X_raw.copy()
        if self.numerical_cols_:
            X_scaled[self.numerical_cols_] = self.scaler_.transform(
                X_raw[self.numerical_cols_]
            )
        return X_scaled

    # ----------------------------------------------------------
    def _select_columns(self, df: pd.DataFrame):
        self.numerical_cols_ = [c for c in self._NUMERICAL_CANDIDATES if c in df.columns]
        self.binary_cols_    = [c for c in self._BINARY_CANDIDATES    if c in df.columns]
        self.feature_cols_   = self.numerical_cols_ + self.binary_cols_

        self._logger.kv("Numerical features", len(self.numerical_cols_))
        self._logger.kv("Binary features",    len(self.binary_cols_))
        self._logger.kv("Tổng features",      len(self.feature_cols_))
        print(f"    Numerical : {self.numerical_cols_}")
        print(f"    Binary    : {self.binary_cols_}")

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols_].copy()
        before = X.isnull().sum().sum()
        if self.numerical_cols_:
            X[self.numerical_cols_] = self.imp_median_.fit_transform(X[self.numerical_cols_])
        if self.binary_cols_:
            X[self.binary_cols_] = self.imp_mode_.fit_transform(X[self.binary_cols_])
        self._logger.info(f"Imputed {before} missing values → còn {X.isnull().sum().sum()}")
        return X

    def _scale(self, X: pd.DataFrame) -> pd.DataFrame:
        X_scaled = X.copy()
        if self.numerical_cols_:
            X_scaled[self.numerical_cols_] = self.scaler_.fit_transform(X[self.numerical_cols_])
        # Binary cols GIỮ NGUYÊN — đã ở cùng đơn vị [0,1]
        self._logger.info("Z-score normalization áp dụng cho numerical cols")
        return X_scaled
