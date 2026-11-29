"""
FuelFlowDynamics - Data Preprocessing
======================================
Handles:
  • Loading the dataset
  • Missing-value imputation
  • Duplicate removal
  • Outlier detection & capping (IQR method)
  • Min-Max normalisation
  • Preprocessed dataset export

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH   = os.path.join(BASE_DIR, "data", "fuel_flow_dataset.csv")
CLEAN_DATA_PATH = os.path.join(BASE_DIR, "data", "fuel_flow_cleaned.csv")
SCALER_PATH     = os.path.join(BASE_DIR, "models", "scaler.pkl")

NUMERIC_COLS = [
    "fuel_flow_rate", "fuel_pressure", "temperature",
    "engine_load",    "engine_rpm",    "fuel_consumption",
    "system_efficiency",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV into a DataFrame and parse timestamp."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    print(f"[load]  Shape: {df.shape}")
    print(f"        Missing values:\n{df.isnull().sum().to_string()}\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing numeric values using forward-fill then
    backward-fill to preserve time-series continuity.
    Any remaining NaNs are filled with the column median.
    """
    before = df.isnull().sum().sum()
    df = df.sort_values("timestamp").reset_index(drop=True)
    df[NUMERIC_COLS] = (
        df[NUMERIC_COLS]
        .ffill()
        .bfill()
        .fillna(df[NUMERIC_COLS].median())
    )
    after = df.isnull().sum().sum()
    print(f"[missing] {before} nulls → {after} nulls after imputation")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. REMOVE DUPLICATES
# ─────────────────────────────────────────────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    print(f"[dupes]  Removed {before - len(df)} duplicate rows → {len(df):,} remaining")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. OUTLIER DETECTION & CAPPING (IQR)
# ─────────────────────────────────────────────────────────────────────────────
def cap_outliers(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """
    Cap extreme values at [Q1 - factor*IQR, Q3 + factor*IQR].
    Returns the cleaned DataFrame and a summary of what was capped.
    """
    total_capped = 0
    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr     = q3 - q1
        lo, hi  = q1 - factor * iqr, q3 + factor * iqr
        n_before = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lower=lo, upper=hi)
        total_capped += n_before
        print(f"  {col:<22} range [{lo:.2f}, {hi:.2f}]  capped: {n_before}")
    print(f"[outliers] Total values capped: {total_capped}\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────
def normalize_features(df: pd.DataFrame, fit: bool = True) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Apply Min-Max scaling to numeric columns.
    Pass fit=False to transform using an already-fitted scaler.
    """
    scaler = MinMaxScaler()
    if not fit:
        scaler = joblib.load(SCALER_PATH)
        df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])
    else:
        df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        print(f"[scaler]  Saved → {SCALER_PATH}")
    return df, scaler


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_preprocessing(save: bool = True) -> pd.DataFrame:
    """
    Full preprocessing pipeline.
    Returns the cleaned & normalised DataFrame.
    """
    print("=" * 55)
    print("  FuelFlowDynamics — Data Preprocessing Pipeline")
    print("=" * 55)

    df = load_data()
    df = handle_missing(df)
    df = remove_duplicates(df)
    df = cap_outliers(df)
    df, _ = normalize_features(df)

    if save:
        os.makedirs(os.path.dirname(CLEAN_DATA_PATH), exist_ok=True)
        df.to_csv(CLEAN_DATA_PATH, index=False)
        print(f"[done]   Clean dataset saved → {CLEAN_DATA_PATH}")

    print("=" * 55)
    return df


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df_clean = run_preprocessing()
    print(df_clean.head())
