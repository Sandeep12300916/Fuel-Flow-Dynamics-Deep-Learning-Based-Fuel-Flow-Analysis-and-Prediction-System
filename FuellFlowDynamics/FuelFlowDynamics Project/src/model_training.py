"""
FuelFlowDynamics - Model Training & Evaluation
================================================
Trains three regression models to predict fuel_flow_rate:
  1. Linear Regression   (baseline)
  2. Random Forest       (ensemble / non-linear)
  3. Gradient Boosting   (boosted ensemble)

Evaluates each using MAE, RMSE, and R² Score.
Persists the best model to models/fuel_model.pkl.

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DATA_PATH = os.path.join(BASE_DIR, "data", "fuel_flow_features.csv")
MODEL_DIR         = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH   = os.path.join(MODEL_DIR, "fuel_model.pkl")
RESULTS_PATH      = os.path.join(MODEL_DIR, "model_results.csv")

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE / TARGET CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "fuel_pressure", "temperature", "engine_load", "engine_rpm",
    "fuel_consumption", "system_efficiency",
    "fuel_efficiency_ratio", "load_efficiency",
    "pressure_to_flow_ratio", "temp_adjusted_flow",
    "rpm_load_interaction",
]
TARGET_COL = "fuel_flow_rate"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(name: str, y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"  {name:<25}  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def train_models(test_size: float = 0.2, random_state: int = 42):
    print("=" * 60)
    print("  FuelFlowDynamics — Model Training Pipeline")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────
    df = pd.read_csv(FEATURE_DATA_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    print(f"[data]   X shape: {X.shape}  |  y shape: {y.shape}")

    # ── Train / test split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"[split]  Train: {len(X_train):,}  Test: {len(X_test):,}\n")

    # ── Define models ─────────────────────────────────────────────────────
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=random_state,
        ),
    }

    # ── Train, predict, evaluate ──────────────────────────────────────────
    results     = []
    trained     = {}
    print("[evaluation]")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        res    = evaluate(name, y_test, y_pred)
        results.append(res)
        trained[name] = model

    # ── Cross-validation (5-fold) on best metric ──────────────────────────
    print("\n[cross-validation — 5-fold R² on training set]")
    for name, model in trained.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        print(f"  {name:<25}  mean={cv_scores.mean():.4f}  std={cv_scores.std():.4f}")

    # ── Select best model by R² ───────────────────────────────────────────
    results_df   = pd.DataFrame(results).sort_values("R2", ascending=False)
    best_name    = results_df.iloc[0]["model"]
    best_model   = trained[best_name]

    print(f"\n[best model]  {best_name}  R²={results_df.iloc[0]['R2']:.4f}")

    # ── Feature importance (tree models) ─────────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        imp = pd.Series(best_model.feature_importances_, index=FEATURE_COLS)
        print("\n[feature importances — top 5]")
        print(imp.sort_values(ascending=False).head(5).to_string())

    # ── Save best model & results ─────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\n[saved]  model  → {BEST_MODEL_PATH}")
    print(f"[saved]  results → {RESULTS_PATH}")
    print("=" * 60)

    return best_model, results_df, X_test, y_test


if __name__ == "__main__":
    best_model, results_df, X_test, y_test = train_models()
    print("\nModel comparison:\n", results_df.to_string(index=False))
