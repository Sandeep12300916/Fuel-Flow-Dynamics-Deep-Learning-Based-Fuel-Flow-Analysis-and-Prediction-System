"""
FuelFlowDynamics - Prediction Script
======================================
Loads the saved best model and predicts fuel_flow_rate
from a dictionary of new sensor readings.

Usage (CLI):
    python prediction.py

Usage (as module):
    from src.prediction import predict_fuel_flow
    result = predict_fuel_flow(temperature=90, fuel_pressure=4.2,
                                engine_rpm=3000, engine_load=75)

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os
import numpy as np
import pandas as pd
import joblib

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH      = os.path.join(BASE_DIR, "models", "fuel_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# Feature order MUST match training
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "fuel_pressure", "temperature", "engine_load", "engine_rpm",
    "fuel_consumption", "system_efficiency",
    "fuel_efficiency_ratio", "load_efficiency",
    "pressure_to_flow_ratio", "temp_adjusted_flow",
    "rpm_load_interaction",
]


def _derive_engineered(row: dict) -> dict:
    """
    Compute engineered features from raw sensor inputs so the
    prediction function only needs the four primary sensor values.
    """
    fp   = row["fuel_pressure"]
    tmp  = row["temperature"]
    load = row["engine_load"]
    rpm  = row["engine_rpm"]

    # Approximate fuel_consumption and system_efficiency
    # (these would be known in a live system; estimated here for standalone use)
    est_flow        = 0.002 * rpm + 0.08 * load + 0.05 * fp + 0.01 * tmp
    fuel_consumption  = max(0.5, est_flow * 0.85 + 0.02 * tmp)
    system_efficiency = max(55, 100 - 0.003 * rpm - 0.10 * max(0, tmp - 85)
                            - 0.05 * max(0, load - 70))

    fuel_efficiency_ratio  = system_efficiency / (fuel_consumption + 1e-6)
    load_efficiency        = load / (rpm + 1e-6)
    pressure_to_flow_ratio = fp   / (est_flow + 1e-6)
    temp_adjusted_flow     = est_flow * (1 + 0.003 * (tmp - 85))
    rpm_load_interaction   = rpm * load

    return {
        "fuel_pressure"         : fp,
        "temperature"           : tmp,
        "engine_load"           : load,
        "engine_rpm"            : rpm,
        "fuel_consumption"      : fuel_consumption,
        "system_efficiency"     : system_efficiency,
        "fuel_efficiency_ratio" : fuel_efficiency_ratio,
        "load_efficiency"       : load_efficiency,
        "pressure_to_flow_ratio": pressure_to_flow_ratio,
        "temp_adjusted_flow"    : temp_adjusted_flow,
        "rpm_load_interaction"  : rpm_load_interaction,
    }


def predict_fuel_flow(
    temperature:    float = 85.0,
    fuel_pressure:  float = 4.0,
    engine_rpm:     float = 2500.0,
    engine_load:    float = 60.0,
) -> float:
    """
    Predict fuel_flow_rate (L/hr) from primary sensor inputs.

    Parameters
    ----------
    temperature   : Engine coolant temperature (°C)
    fuel_pressure : Fuel rail pressure (bar)
    engine_rpm    : Engine revolutions per minute
    engine_load   : Engine load percentage (0–100)

    Returns
    -------
    float  Predicted fuel flow rate in L/hr
    """
    model = joblib.load(MODEL_PATH)

    raw = {
        "temperature"  : temperature,
        "fuel_pressure": fuel_pressure,
        "engine_rpm"   : engine_rpm,
        "engine_load"  : engine_load,
    }
    features = _derive_engineered(raw)
    X = pd.DataFrame([features])[FEATURE_COLS]

    prediction = model.predict(X)[0]
    return round(float(prediction), 4)


# ─────────────────────────────────────────────────────────────────────────────
# CLI demonstration
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        {"temperature": 85,  "fuel_pressure": 4.0, "engine_rpm": 2500, "engine_load": 60},
        {"temperature": 100, "fuel_pressure": 5.5, "engine_rpm": 4000, "engine_load": 85},
        {"temperature": 65,  "fuel_pressure": 2.5, "engine_rpm": 1200, "engine_load": 25},
    ]

    print("=" * 55)
    print("  FuelFlowDynamics — Prediction Engine")
    print("=" * 55)
    print(f"  {'Temp':>6} {'Pressure':>10} {'RPM':>7} {'Load':>7} │ {'Pred Flow':>12}")
    print("  " + "-" * 53)

    for tc in test_cases:
        pred = predict_fuel_flow(**tc)
        print(f"  {tc['temperature']:>5}°C  {tc['fuel_pressure']:>8} bar  "
              f"{tc['engine_rpm']:>6} rpm  {tc['engine_load']:>5}%  │  {pred:>9.4f} L/hr")

    print("=" * 55)
