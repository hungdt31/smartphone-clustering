# steps/step1_loader.py
# ============================================================
# BƯỚC 1: LOAD & KHÁM PHÁ DỮ LIỆU
# ============================================================

import pandas as pd
from utils.logger import PipelineLogger


class DataLoader:
    """
    Chịu trách nhiệm đọc dữ liệu từ CSV và in thông tin tổng quan.

    Attributes
    ----------
    filepath : str
        Đường dẫn đến file CSV.
    df_      : pd.DataFrame
        DataFrame gốc sau khi load (None trước khi gọi load()).
    """

    _COLUMN_ALIASES = {
        "brand": "brand_name",
        "price_inr": "price",
        "ram_gb": "ram_capacity",
        "storage_gb": "internal_memory",
        "battery_mah": "battery_capacity",
        "display_size_inch": "screen_size",
        "refresh_rate_hz": "refresh_rate",
        "rear_camera_mp": "primary_camera_rear",
        "front_camera_mp": "primary_camera_front",
        "fast_charging_w": "fast_charging",
        "5g_support": "has_5g",
    }

    def __init__(self, filepath: str, chunksize: int = 100_000, max_rows: int | None = None):
        self.filepath  = filepath
        self.chunksize = chunksize
        self.max_rows  = max_rows
        self.df_       = None
        self._logger   = PipelineLogger()

    # ----------------------------------------------------------
    def load(self) -> pd.DataFrame:
        """Đọc CSV theo chunk, chuẩn hóa schema, lưu vào self.df_ và trả về."""
        self._logger.section("BƯỚC 1: LOAD DỮ LIỆU")
        try:
            chunks = []
            rows_loaded = 0

            for i, chunk in enumerate(pd.read_csv(self.filepath, chunksize=self.chunksize), start=1):
                if self.max_rows is not None:
                    remaining = self.max_rows - rows_loaded
                    if remaining <= 0:
                        break
                    chunk = chunk.head(remaining)

                chunk = self._prepare_chunk(chunk)
                chunks.append(chunk)
                rows_loaded += len(chunk)
                self._logger.info(f"Đã xử lý chunk {i}: {len(chunk):,} dòng")

                del chunk

            if not chunks:
                raise ValueError("File CSV rỗng hoặc max_rows <= 0.")

            self.df_ = pd.concat(chunks, ignore_index=True)
            del chunks

            self._logger.info(f"Đọc thành công: {self.filepath}")
            self._logger.info(f"Số dòng giữ trong RAM: {len(self.df_):,}")
        except FileNotFoundError:
            self._logger.error(f"Không tìm thấy file: {self.filepath}")
            raise
        return self.df_

    # ----------------------------------------------------------
    def _prepare_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Chuẩn hóa tên cột và giảm footprint bộ nhớ cho từng chunk."""
        chunk = chunk.rename(columns=self._COLUMN_ALIASES)
        numeric_cols = chunk.select_dtypes(include=["number"]).columns
        for col in numeric_cols:
            chunk[col] = pd.to_numeric(chunk[col], downcast="integer")
            if chunk[col].dtype == "float64":
                chunk[col] = pd.to_numeric(chunk[col], downcast="float")
        return chunk

    # ----------------------------------------------------------
    def explore(self) -> None:
        """In thông tin tổng quan về dataset."""
        if self.df_ is None:
            raise RuntimeError("Gọi load() trước khi explore().")

        df = self.df_
        self._logger.kv("Shape", df.shape)
        self._logger.kv("Columns", list(df.columns))

        print("\n  --- Kiểu dữ liệu ---")
        print(df.dtypes.to_string())

        missing = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
        missing = missing[missing > 0]
        if not missing.empty:
            print("\n  --- Missing values (%) ---")
            print(missing.round(2).to_string())
        else:
            self._logger.info("Không có missing values")

        print("\n  --- Thống kê mô tả (numerical) ---")
        print(df.describe().round(2).to_string())

    # ----------------------------------------------------------
    @property
    def shape(self):
        return self.df_.shape if self.df_ is not None else None
