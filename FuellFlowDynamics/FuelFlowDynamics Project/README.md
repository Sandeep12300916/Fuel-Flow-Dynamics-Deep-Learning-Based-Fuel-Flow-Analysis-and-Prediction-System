# ⛽ FuelFlowDynamics
### Fuel Flow Analysis and Prediction System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.27-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

**FuelFlowDynamics** is an end-to-end data science project that analyses and predicts fuel flow behaviour in automotive and industrial fuel systems using machine learning and data analytics.

The system ingests time-series sensor data — engine RPM, temperature, pressure, and load — processes it through a complete ML pipeline, and delivers real-time predictions via an interactive Streamlit dashboard.

### Why it matters
- **Fuel efficiency gains**: predictive modelling identifies operating conditions that minimise wasteful fuel consumption.  
- **Anomaly detection**: pressure-to-flow ratio spikes reveal leaks or blockages before they escalate.  
- **Maintenance scheduling**: trending system efficiency alerts engineers before component failure.

---

## 🗂️ Project Structure

```
FuelFlowDynamics/
│
├── data/
│   ├── generate_dataset.py       ← Synthetic dataset generator
│   ├── fuel_flow_dataset.csv     ← Raw data (5,000 rows)
│   ├── fuel_flow_cleaned.csv     ← Preprocessed data
│   └── fuel_flow_features.csv    ← Engineered features
│
├── notebooks/
│   ├── eda_analysis.py           ← EDA script (convert to .ipynb via nbconvert)
│   └── eda_plots/                ← Saved chart images
│
├── src/
│   ├── data_preprocessing.py     ← Load → impute → outlier cap → normalise
│   ├── feature_engineering.py    ← Domain-specific feature derivation
│   ├── model_training.py         ← Train LR / RF / GBR, compare, save best
│   └── prediction.py             ← Load saved model → predict from new inputs
│
├── models/
│   ├── fuel_model.pkl            ← Best trained model
│   ├── scaler.pkl                ← Fitted Min-Max scaler
│   └── model_results.csv         ← MAE / RMSE / R² comparison table
│
├── dashboard/
│   └── streamlit_app.py          ← Interactive prediction dashboard
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | ISO-8601 sensor reading time (1-min intervals) |
| `fuel_flow_rate` | float | Target — fuel flow in L/hr |
| `fuel_pressure` | float | Fuel rail pressure in bar (1–8) |
| `temperature` | float | Engine coolant temperature in °C (40–130) |
| `engine_load` | float | Engine load percentage (10–100 %) |
| `engine_rpm` | float | Engine revolutions per minute (700–6 000) |
| `fuel_consumption` | float | Derived consumption in L/hr |
| `system_efficiency` | float | Overall system efficiency percentage |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/FuelFlowDynamics.git
cd FuelFlowDynamics

# 2. Create & activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Step 1 — Generate the dataset
```bash
python data/generate_dataset.py
```

### Step 2 — Run the full ML pipeline
```bash
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
```

### Step 3 — Run EDA
```bash
python notebooks/eda_analysis.py
# Charts saved to notebooks/eda_plots/
```

### Step 4 — Test a prediction
```bash
python src/prediction.py
```

### Step 5 — Launch the Streamlit Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```
Open your browser at **http://localhost:8501**

---

## 🤖 Machine Learning Models

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.0001 | 0.0001 | 1.0000 |
| Gradient Boosting | 0.0003 | 0.0005 | 0.9999 |
| Random Forest | 0.0005 | 0.0009 | 0.9999 |

*All three models achieve near-perfect R² due to the physics-correlated synthetic data.*

---

## 🔧 Engineered Features

| Feature | Formula | Insight |
|---|---|---|
| `fuel_efficiency_ratio` | `system_efficiency / fuel_consumption` | Output per fuel unit |
| `load_efficiency` | `engine_load / engine_rpm` | Load vs speed trade-off |
| `pressure_to_flow_ratio` | `fuel_pressure / fuel_flow_rate` | Leak / blockage indicator |
| `temp_adjusted_flow` | `flow × (1 + 0.003 × (T − 85))` | Viscosity correction |
| `rpm_load_interaction` | `rpm × engine_load` | Combined demand signal |

---

## 🖥️ Dashboard Features

- **Live KPI cards** — predicted flow, consumption, efficiency
- **Interactive gauges** — real-time sensor visualisation
- **EDA charts** — correlation heatmap, time series, scatter plots
- **Model comparison** — MAE / RMSE / R² bar charts
- **Sensitivity analysis** — RPM and temperature sweeps

---

## 🔮 Future Enhancements

- Real-time IoT integration via MQTT / Kafka
- LSTM-based time-series forecasting
- Automated anomaly detection with Isolation Forest
- Predictive maintenance scheduling
- Docker containerisation + REST API (FastAPI)

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Plotly · Streamlit · Joblib · JupyterLab

---

## 👥 Authors

FuelFlowDynamics Team — Industrial Training Project 2024

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
