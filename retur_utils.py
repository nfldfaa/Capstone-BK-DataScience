"""Utilitas preprocessing untuk Capstone Prediksi Pengajuan Retur Pesanan E-Commerce.

File ini dipakai bersama oleh notebook (training) dan aplikasi Streamlit (inferensi),
sehingga model yang disimpan (Pipeline .joblib) bisa dimuat di kedua tempat.

Isi:
- DataCleaner : pembersihan berbasis aturan (stateless) -> placeholder jadi NaN,
                penulisan kategori diseragamkan, teks angka diubah ke numerik,
                nilai di luar rentang logis jadi NaN, kolom leakage/tidak relevan dibuang.
- IQRClipper  : penanganan outlier dengan batas IQR yang DIPELAJARI DARI DATA LATIH saja.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "return_requested"

# Nilai pengganti (placeholder) yang sebenarnya berarti "kosong"
PLACEHOLDERS = {"?", "-", "tidak diisi", "", "nan", "none", "null", "n/a", "na"}

# Kolom yang dibuang pada skenario preprocessing
DROP_COLS = [
    "order_id",              # ID unik, tidak punya makna prediktif
    "return_reason",         # LEAKAGE: alasan retur baru ada setelah retur diajukan
    "order_date",            # tanggal transaksi, tidak menunjukkan pola terhadap target
    "origin_zone_code",      # kode mirip ID (>10 ribu nilai unik, 40% kosong)
    "product_certification", # 95% kosong
    "customer_city",         # ~100 kota, hubungan dengan target sangat lemah (Cramer V 0,07)
]

# Label baku untuk setiap kolom kategorikal (kunci = huruf kecil)
CANONICAL = {
    "customer_segment": ["Consumer", "Small Business", "Enterprise", "Premium"],
    "order_priority": ["Low", "Normal", "High", "Urgent"],
    "delivery_status": ["Delivered", "In Transit", "Delayed", "Failed Delivery"],
    "package_size": ["Small", "Medium", "Large", "Oversized"],
    "product_category": [
        "Electronics", "Fashion", "Home & Kitchen", "Grocery", "Beauty",
        "Sports & Fitness", "Books", "Toys", "Health & Personal Care",
        "Office Supplies", "Automotive", "Pet Supplies",
    ],
    "payment_method": [
        "Credit Card", "Debit Card", "PayPal", "Digital Wallet",
        "Bank Transfer", "Cash on Delivery",
    ],
    "shipping_method": ["Standard", "International", "Express", "Economy", "Same Day"],
    "preferred_contact_channel": ["App Push", "Email", "Phone", "SMS"],
}
CITY_COL = "customer_city"

# Rentang nilai order_value_band (ordinal). "Oct-49" adalah "10-49" yang rusak oleh Excel.
VALUE_BAND_ORDER = ["10-49", "50-99", "100-499", "500-999", "1000+"]

# Rentang logis untuk kolom numerik (di luar rentang -> NaN)
VALID_RANGE = {
    "customer_rating": (1, 5),
    "warehouse_processing_hours": (0, 168),   # maksimum wajar 1 minggu
    "promised_delivery_days": (0, 60),
    "delivery_attempts": (1, 10),
    "account_age_months": (0, 600),
    "product_weight_kg": (0.01, 1000),
    "survey_satisfaction_score": (0, 10),
    "order_amount_hike_pct": (0, 100),
    "support_contact_count": (0, 50),
    "locker_distance_km": (0, 500),
    "estimated_monthly_spend_usd": (0, 100000),
}

NUMERIC_FEATURES = [
    "product_weight_kg", "account_age_months", "order_value_band",
    "promised_delivery_days", "warehouse_processing_hours", "customer_rating",
    "delivery_attempts", "survey_satisfaction_score", "order_amount_hike_pct",
    "support_contact_count", "locker_distance_km", "estimated_monthly_spend_usd",
]
CATEGORICAL_FEATURES = list(CANONICAL.keys())
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Kolom kontinu yang outlier-nya dipotong dengan IQR (dipelajari dari data latih)
CLIP_FEATURES = ["product_weight_kg", "locker_distance_km", "warehouse_processing_hours"]


def _to_missing(s: pd.Series) -> pd.Series:
    """Ubah placeholder menjadi NaN dan rapikan spasi."""
    s = s.astype("object")
    out = s.where(s.isna(), s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True))
    mask = out.astype(str).str.lower().isin(PLACEHOLDERS)
    return out.mask(mask, np.nan)


def _parse_account_age(v):
    if pd.isna(v):
        return np.nan
    t = str(v).strip().lower()
    if t.startswith("<"):
        return 0.0          # "<1" bulan -> 0
    if t.startswith(">"):
        return 21.0         # ">20" bulan -> 21 (batas atas terbuka)
    m = re.search(r"\d+(\.\d+)?", t)
    return float(m.group()) if m else np.nan


def _parse_value_band(v):
    if pd.isna(v):
        return np.nan
    t = str(v).strip()
    if t.lower() == "oct-49":
        t = "10-49"
    return float(VALUE_BAND_ORDER.index(t)) if t in VALUE_BAND_ORDER else np.nan


def clean_dataframe(df: pd.DataFrame, drop_cols=True) -> pd.DataFrame:
    """Pembersihan berbasis aturan, baris per baris (tidak mempelajari statistik data)."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = _to_missing(df[col])

    # Kategori: samakan penulisan (huruf besar/kecil & spasi)
    for col, labels in CANONICAL.items():
        if col in df.columns:
            lookup = {l.lower(): l for l in labels}
            df[col] = df[col].map(lambda v: lookup.get(str(v).lower(), str(v).title()) if pd.notna(v) else np.nan)
    if CITY_COL in df.columns:
        df[CITY_COL] = df[CITY_COL].map(lambda v: str(v).title() if pd.notna(v) else np.nan)

    # Teks angka -> numerik
    if "account_age_months" in df.columns:
        df["account_age_months"] = df["account_age_months"].map(_parse_account_age)
    if "order_value_band" in df.columns:
        df["order_value_band"] = df["order_value_band"].map(_parse_value_band)
    for col in ["product_weight_kg", "promised_delivery_days", "customer_rating", "delivery_attempts"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Nilai di luar rentang logis -> NaN
    for col, (lo, hi) in VALID_RANGE.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    if drop_cols:
        df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df


class DataCleaner(BaseEstimator, TransformerMixin):
    """Transformer sklearn untuk clean_dataframe. Stateless, aman dipakai di Pipeline."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = clean_dataframe(pd.DataFrame(X))
        for col in FEATURES:                 # pastikan semua fitur ada & urutannya tetap
            if col not in X.columns:
                X[col] = np.nan
        return X[FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES, dtype=object)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Memotong outlier ke batas [Q1 - k*IQR, Q3 + k*IQR]; batas dihitung dari data latih."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
