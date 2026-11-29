"""
FuelFlowDynamics — Streamlit Dashboard
========================================
Interactive dashboard for real-time fuel flow prediction and analytics.

Run:
    cd FuelFlowDynamics
    streamlit run dashboard/streamlit_app.py

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os, sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express       as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── resolve paths regardless of cwd ──────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
MODEL_PATH  = os.path.join(BASE_DIR, "models", "fuel_model.pkl")
DATA_PATH   = os.path.join(BASE_DIR, "data",   "fuel_flow_features.csv")
RESULTS_PATH= os.path.join(BASE_DIR, "models", "model_results.csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FuelFlowDynamics",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
      background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
      border-radius: 12px; padding: 1.2rem 1.5rem; color: white;
      text-align: center; margin-bottom: 0.5rem;
  }
  .metric-card h2 { font-size: 2rem; margin: 0; font-weight: 700; }
  .metric-card p  { font-size: 0.85rem; margin: 0; opacity: 0.85; }
  .stSidebar { background: #0f172a; }
  h1, h2, h3 { color: #1e3a8a; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CACHED LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

@st.cache_data
def load_results():
    return pd.read_csv(RESULTS_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE DERIVATION (mirrors prediction.py)
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "fuel_pressure", "temperature", "engine_load", "engine_rpm",
    "fuel_consumption", "system_efficiency",
    "fuel_efficiency_ratio", "load_efficiency",
    "pressure_to_flow_ratio", "temp_adjusted_flow",
    "rpm_load_interaction",
]

def derive_and_predict(model, fp, tmp, load, rpm):
    est_flow  = 0.002*rpm + 0.08*load + 0.05*fp + 0.01*tmp
    fuel_cons = max(0.5, est_flow*0.85 + 0.02*tmp)
    sys_eff   = max(55,  100 - 0.003*rpm - 0.1*max(0,tmp-85) - 0.05*max(0,load-70))
    row = {
        "fuel_pressure"         : fp,
        "temperature"           : tmp,
        "engine_load"           : load,
        "engine_rpm"            : rpm,
        "fuel_consumption"      : fuel_cons,
        "system_efficiency"     : sys_eff,
        "fuel_efficiency_ratio" : sys_eff / (fuel_cons + 1e-6),
        "load_efficiency"       : load   / (rpm + 1e-6),
        "pressure_to_flow_ratio": fp     / (est_flow + 1e-6),
        "temp_adjusted_flow"    : est_flow * (1 + 0.003*(tmp - 85)),
        "rpm_load_interaction"  : rpm * load,
    }
    X    = pd.DataFrame([row])[FEATURE_COLS]
    pred = model.predict(X)[0]
    return float(pred), fuel_cons, sys_eff


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/fuel.png", width=72)
    st.markdown("## ⛽ FuelFlowDynamics")
    st.markdown("*Data-Driven Fuel System Intelligence*")
    st.divider()

    st.markdown("### 🎛️ Sensor Inputs")
    temperature   = st.slider("🌡️ Temperature (°C)",    40,  130, 85)
    fuel_pressure = st.slider("🔴 Fuel Pressure (bar)",  1,    8,  4)
    engine_rpm    = st.slider("⚙️ Engine RPM",          700, 6000, 2500, step=50)
    engine_load   = st.slider("📊 Engine Load (%)",      10,  100, 60)

    st.divider()
    page = st.radio("📄 Navigation", [
        "🏠 Overview",
        "📈 EDA & Trends",
        "🤖 Model Performance",
        "🔮 Prediction Engine",
    ])


# ─────────────────────────────────────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────────────────────────────────────
model   = load_model()
df      = load_data()
results = load_results()

pred_flow, pred_cons, pred_eff = derive_and_predict(
    model, fuel_pressure, temperature, engine_load, engine_rpm
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.title("⛽ FuelFlowDynamics")
    st.markdown("#### Real-Time Fuel Flow Analysis & Prediction System")
    st.divider()

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <p>Predicted Fuel Flow</p><h2>{pred_flow:.3f}</h2><p>L/hr (normalised)</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <p>Est. Fuel Consumption</p><h2>{pred_cons:.3f}</h2><p>L/hr</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <p>System Efficiency</p><h2>{pred_eff:.1f}%</h2><p>Operating point</p>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <p>Dataset Size</p><h2>{len(df):,}</h2><p>sensor readings</p>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Live gauges
    st.markdown("### 📡 Live Sensor Gauges")
    g1, g2, g3, g4 = st.columns(4)
    gauge_cfg = [
        (g1, "Temperature",   temperature,   40, 130, "°C"),
        (g2, "Fuel Pressure", fuel_pressure,  1,   8, "bar"),
        (g3, "Engine RPM",    engine_rpm,    700, 6000, "rpm"),
        (g4, "Engine Load",   engine_load,    10, 100, "%"),
    ]
    for col, label, val, lo, hi, unit in gauge_cfg:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=val,
            title={"text": f"{label} ({unit})", "font": {"size": 13}},
            gauge={
                "axis"     : {"range": [lo, hi]},
                "bar"      : {"color": "#2563EB"},
                "bgcolor"  : "white",
                "steps"    : [
                    {"range": [lo,  lo + (hi-lo)*0.4], "color": "#DBEAFE"},
                    {"range": [lo + (hi-lo)*0.4, lo + (hi-lo)*0.75], "color": "#BFDBFE"},
                    {"range": [lo + (hi-lo)*0.75, hi], "color": "#93C5FD"},
                ],
            },
        ))
        fig.update_layout(height=200, margin=dict(t=40, b=10, l=10, r=10))
        col.plotly_chart(fig, use_container_width=True)

    # Dataset sample
    st.markdown("### 📋 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, height=300)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EDA & TRENDS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 EDA & Trends":
    st.title("📈 EDA & Trend Analysis")
    st.divider()

    # Time series
    st.markdown("### ⏱️ Fuel Flow Over Time (first 1,000 readings)")
    fig = px.line(
        df.head(1000), x="timestamp", y="fuel_flow_rate",
        color_discrete_sequence=["#2563EB"],
        labels={"fuel_flow_rate": "Fuel Flow Rate", "timestamp": "Time"},
    )
    fig.update_layout(height=320)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔥 Correlation Heatmap")
        num_cols = ["fuel_flow_rate","fuel_pressure","temperature",
                    "engine_load","engine_rpm","fuel_consumption","system_efficiency"]
        corr_data = df[num_cols].corr().round(2)
        fig = px.imshow(
            corr_data, text_auto=True, color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, aspect="auto",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### ⚙️ RPM vs Fuel Flow Rate")
        fig = px.scatter(
            df.sample(1000, random_state=42), x="engine_rpm", y="fuel_flow_rate",
            color="engine_load", color_continuous_scale="Viridis",
            opacity=0.6, labels={"engine_rpm": "Engine RPM", "fuel_flow_rate": "Fuel Flow"},
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### 🌡️ Temperature vs Fuel Consumption")
        fig = px.scatter(
            df.sample(1000, random_state=1), x="temperature", y="fuel_consumption",
            color="system_efficiency", color_continuous_scale="Plasma",
            trendline="ols", opacity=0.5,
            labels={"temperature": "Temperature", "fuel_consumption": "Fuel Consumption"},
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown("### 📊 Engine Load Distribution")
        fig = px.histogram(
            df, x="engine_load", nbins=30,
            color_discrete_sequence=["#7C3AED"],
            labels={"engine_load": "Engine Load (%)"},
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.title("🤖 ML Model Performance")
    st.divider()

    st.markdown("### 📊 Model Comparison Table")
    st.dataframe(results.style.highlight_min("MAE", color="#DCFCE7")
                              .highlight_min("RMSE", color="#DCFCE7")
                              .highlight_max("R2",   color="#DCFCE7"),
                 use_container_width=True)

    col1, col2, col3 = st.columns(3)
    for col, metric in zip([col1, col2, col3], ["MAE", "RMSE", "R2"]):
        fig = px.bar(
            results, x="model", y=metric,
            color="model", text=metric,
            color_discrete_sequence=["#2563EB","#16A34A","#DC2626"],
            title=f"Model Comparison — {metric}",
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(height=350, showlegend=False,
                          xaxis_title="", yaxis_title=metric)
        col.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🔍 Feature Importance (if available)")
    if hasattr(model, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Feature"   : FEATURE_COLS,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Blues",
                     title="Feature Importances")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        coef = model.coef_
        imp_df = pd.DataFrame({
            "Feature"    : FEATURE_COLS,
            "Coefficient": np.abs(coef),
        }).sort_values("Coefficient", ascending=True)
        fig = px.bar(imp_df, x="Coefficient", y="Feature", orientation="h",
                     color="Coefficient", color_continuous_scale="Blues",
                     title="Linear Regression |Coefficients|")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: PREDICTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Prediction Engine":
    st.title("🔮 Fuel Flow Prediction Engine")
    st.markdown("Adjust sensor sliders in the sidebar, then click **Predict**.")
    st.divider()

    if st.button("⚡ Run Prediction", type="primary", use_container_width=True):
        pred, cons, eff = derive_and_predict(
            model, fuel_pressure, temperature, engine_load, engine_rpm
        )
        st.success(f"### Predicted Fuel Flow Rate: **{pred:.4f} L/hr (normalised)**")

        r1, r2, r3 = st.columns(3)
        r1.metric("🔥 Estimated Fuel Consumption", f"{cons:.3f} L/hr")
        r2.metric("⚡ Estimated System Efficiency", f"{eff:.1f} %")
        r3.metric("📈 Flow-to-Consumption Ratio",   f"{pred/max(cons,0.001):.3f}")

        # What-if scenario sweep
        st.markdown("### 📉 Sensitivity Analysis — RPM Sweep")
        rpm_vals  = np.linspace(700, 6000, 50)
        pred_vals = [derive_and_predict(model, fuel_pressure, temperature, engine_load, r)[0]
                     for r in rpm_vals]
        sweep_df  = pd.DataFrame({"RPM": rpm_vals, "Predicted Flow": pred_vals})
        fig = px.line(sweep_df, x="RPM", y="Predicted Flow",
                      title="Predicted Fuel Flow Rate across RPM Range",
                      color_discrete_sequence=["#2563EB"])
        fig.add_vline(x=engine_rpm, line_dash="dash", line_color="red",
                      annotation_text="Current RPM")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🌡️ Sensitivity Analysis — Temperature Sweep")
        tmp_vals  = np.linspace(40, 130, 50)
        pred_tmp  = [derive_and_predict(model, fuel_pressure, t, engine_load, engine_rpm)[0]
                     for t in tmp_vals]
        tmp_df    = pd.DataFrame({"Temperature (°C)": tmp_vals, "Predicted Flow": pred_tmp})
        fig2 = px.line(tmp_df, x="Temperature (°C)", y="Predicted Flow",
                       color_discrete_sequence=["#DC2626"])
        fig2.add_vline(x=temperature, line_dash="dash", line_color="blue",
                       annotation_text="Current Temp")
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("👈 Set sensor values in the sidebar and click **Run Prediction**.")
