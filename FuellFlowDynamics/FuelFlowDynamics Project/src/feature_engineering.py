"""
FuelFlowDynamics - Feature Engineering
========================================
Derives domain-specific features that improve model accuracy:

  • fuel_efficiency_ratio     — how much work is extracted per unit of fuel
  • load_efficiency           — engine load relative to RPM demand
  • pressure_to_flow_ratio    — pressure utilisation per flow unit
  • temp_adjusted_flow        — flow corrected for ambient temperature deviation
  • rpm_load_interaction      — combined RPM × load signal

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os
import pandas as pd
import numpy as np

BASE_DIR         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DATA_PATH  = os.path.join(BASE_DIR, "data", "fuel_flow_cleaned.csv")
FEATURE_DATA_PATH= os.path.join(BASE_DIR, "data", "fuel_flow_features.csv")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a preprocessed DataFrame (already normalised OR raw).
    Returns the DataFrame with new engineered columns appended.
    """
    df = df.copy()

    # ── 1. Fuel Efficiency Ratio ─────────────────────────────────────────────
    # How much system output (efficiency %) is generated per unit fuel consumed.
    # Higher ratio → better fuel utilisation.
    df["fuel_efficiency_ratio"] = (
        df["system_efficiency"] / (df["fuel_consumption"] + 1e-6)
    ).round(5)

    # ── 2. Load Efficiency ───────────────────────────────────────────────────
    # Engine load normalised by RPM: high load at low RPM = inefficient.
    df["load_efficiency"] = (
        df["engine_load"] / (df["engine_rpm"] + 1e-6)
    ).round(6)

    # ── 3. Pressure-to-Flow Ratio ────────────────────────────────────────────
    # Detects blockages / leaks: unexpected high pressure with low flow
    # signals a restriction; low pressure with high flow signals a leak.
    df["pressure_to_flow_ratio"] = (
        df["fuel_pressure"] / (df["fuel_flow_rate"] + 1e-6)
    ).round(5)

    # ── 4. Temperature-Adjusted Flow ─────────────────────────────────────────
    # Compensates for the known ~0.3 % / °C viscosity-driven flow change.
    # Reference temperature is 85 °C (engine design point).
    REF_TEMP = 85.0
    df["temp_adjusted_flow"] = (
        df["fuel_flow_rate"] * (1 + 0.003 * (df["temperature"] - REF_TEMP))
    ).round(4)

    # ── 5. RPM × Load Interaction ────────────────────────────────────────────
    # Captures the non-linear interaction between speed and load —
    # a strong predictor of instantaneous fuel demand.
    df["rpm_load_interaction"] = (
        df["engine_rpm"] * df["engine_load"]
    ).round(4)

    print("[features] New columns added:")
    new_cols = [
        "fuel_efficiency_ratio", "load_efficiency",
        "pressure_to_flow_ratio", "temp_adjusted_flow",
        "rpm_load_interaction",
    ]
    for c in new_cols:
        print(f"  {c:<28}  mean={df[c].mean():.4f}  std={df[c].std():.4f}")

    return df


def run_feature_engineering(save: bool = True) -> pd.DataFrame:
    print("=" * 55)
    print("  FuelFlowDynamics — Feature Engineering Pipeline")
    print("=" * 55)

    df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["timestamp"])
    df = engineer_features(df)

    if save:
        os.makedirs(os.path.dirname(FEATURE_DATA_PATH), exist_ok=True)
        df.to_csv(FEATURE_DATA_PATH, index=False)
        print(f"\n[done]  Feature dataset saved → {FEATURE_DATA_PATH}")

    print("=" * 55)
    return df


if __name__ == "__main__":
    df_features = run_feature_engineering()
    print(df_features.tail())
