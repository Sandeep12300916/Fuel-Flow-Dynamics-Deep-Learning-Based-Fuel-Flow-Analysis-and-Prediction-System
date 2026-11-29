"""
FuelFlowDynamics - Synthetic Dataset Generator
================================================
Generates a realistic 5000-row fuel flow dataset simulating
automotive / industrial fuel system sensor readings.

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

N_ROWS       = 5000
START_TIME   = datetime(2024, 1, 1, 0, 0, 0)
INTERVAL_SEC = 60          # one reading per minute

# ── Timestamps ────────────────────────────────────────────────────────────────
timestamps = [START_TIME + timedelta(seconds=i * INTERVAL_SEC)
              for i in range(N_ROWS)]

# ── Primary signals (physics-informed correlations) ──────────────────────────
engine_rpm  = np.random.normal(loc=2500, scale=600, size=N_ROWS).clip(700, 6000)
engine_load = np.random.uniform(10, 100, size=N_ROWS)          # %
temperature = np.random.normal(loc=85,  scale=15,  size=N_ROWS).clip(40, 130)  # °C
fuel_pressure = (
    2.5
    + 0.003  * engine_rpm
    + 0.05   * engine_load
    + np.random.normal(0, 0.5, N_ROWS)
).clip(1.0, 8.0)                                               # bar

# ── Target: fuel_flow_rate  (L/hr) – physics-correlated ──────────────────────
fuel_flow_rate = (
    0.002 * engine_rpm
    + 0.08  * engine_load
    + 0.05  * fuel_pressure
    + 0.01  * temperature
    + np.random.normal(0, 1.2, N_ROWS)
).clip(1.0, 50.0)

# ── Derived signals ───────────────────────────────────────────────────────────
fuel_consumption = (
    fuel_flow_rate * 0.85
    + 0.02 * temperature
    + np.random.normal(0, 0.8, N_ROWS)
).clip(0.5, 45.0)

system_efficiency = (
    100
    - 0.003 * engine_rpm
    - 0.10  * (temperature - 85).clip(0)
    - 0.05  * (engine_load  - 70).clip(0)
    + np.random.normal(0, 2, N_ROWS)
).clip(55, 99)

# ── Inject ~2 % missing values to simulate sensor dropout ────────────────────
def inject_nulls(array, frac=0.02):
    arr = array.astype(float).copy()
    idx = np.random.choice(len(arr), size=int(len(arr) * frac), replace=False)
    arr[idx] = np.nan
    return arr

fuel_flow_rate   = inject_nulls(fuel_flow_rate)
temperature      = inject_nulls(temperature)
fuel_pressure    = inject_nulls(fuel_pressure)
fuel_consumption = inject_nulls(fuel_consumption)

# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "timestamp"        : timestamps,
    "fuel_flow_rate"   : np.round(fuel_flow_rate,   3),
    "fuel_pressure"    : np.round(fuel_pressure,    3),
    "temperature"      : np.round(temperature,      2),
    "engine_load"      : np.round(engine_load,      2),
    "engine_rpm"       : np.round(engine_rpm,       0).astype(float),
    "fuel_consumption" : np.round(fuel_consumption, 3),
    "system_efficiency": np.round(system_efficiency,2),
})

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "fuel_flow_dataset.csv"
df.to_csv(out_path, index=False)
print(f"[✓] Dataset saved → {out_path}")
print(f"    Rows    : {len(df):,}")
print(f"    Columns : {list(df.columns)}")
print(f"\n{df.describe().round(3)}")
