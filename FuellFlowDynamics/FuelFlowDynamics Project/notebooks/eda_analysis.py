"""
FuelFlowDynamics - Exploratory Data Analysis
=============================================
Generates and saves all EDA charts to /notebooks/eda_plots/

Run:  python notebooks/eda_analysis.py
      (or open as a Jupyter notebook after nbconvert)

Author  : FuelFlowDynamics Team
Version : 1.0
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "fuel_flow_features.csv")
PLOT_DIR   = os.path.join(BASE_DIR, "notebooks", "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="deep")
PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#D97706", "#7C3AED"]
FIG_DPI  = 150

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

NUMERIC = [
    "fuel_flow_rate", "fuel_pressure", "temperature",
    "engine_load",    "engine_rpm",    "fuel_consumption",
    "system_efficiency",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. DISTRIBUTION OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("FuelFlowDynamics — Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
axes = axes.flatten()
for i, col in enumerate(NUMERIC):
    axes[i].hist(df[col].dropna(), bins=40, color=PALETTE[i % len(PALETTE)],
                 edgecolor="white", linewidth=0.5)
    axes[i].set_title(col.replace("_", " ").title(), fontsize=11)
    axes[i].set_xlabel("Value")
    axes[i].set_ylabel("Frequency")
axes[-1].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_distributions.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 01_distributions.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 2. CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[NUMERIC].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.5, linecolor="white", ax=ax,
    cbar_kws={"shrink": 0.8},
    annot_kws={"size": 9},
)
ax.set_title("Correlation Matrix — Fuel System Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_correlation_heatmap.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 02_correlation_heatmap.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FUEL FLOW vs ENGINE LOAD
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
sc = ax.scatter(df["engine_load"], df["fuel_flow_rate"],
                c=df["engine_rpm"], cmap="viridis", alpha=0.4, s=8)
plt.colorbar(sc, ax=ax, label="Engine RPM")
ax.set_xlabel("Engine Load (%)", fontsize=12)
ax.set_ylabel("Fuel Flow Rate (normalised)", fontsize=12)
ax.set_title("Fuel Flow Rate vs Engine Load  (coloured by RPM)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_flow_vs_load.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 03_flow_vs_load.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TEMPERATURE vs FUEL CONSUMPTION
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["temperature"], df["fuel_consumption"],
           color=PALETTE[2], alpha=0.3, s=8, label="Data points")
# regression line
m, b = np.polyfit(df["temperature"].dropna(), df["fuel_consumption"].dropna(), 1)
x_line = np.linspace(df["temperature"].min(), df["temperature"].max(), 200)
ax.plot(x_line, m * x_line + b, color="black", linewidth=2, label=f"Trend (slope={m:.3f})")
ax.set_xlabel("Temperature (normalised °C)", fontsize=12)
ax.set_ylabel("Fuel Consumption (normalised)", fontsize=12)
ax.set_title("Temperature vs Fuel Consumption", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_temp_vs_consumption.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 04_temp_vs_consumption.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 5. RPM vs FUEL FLOW
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# scatter
axes[0].scatter(df["engine_rpm"], df["fuel_flow_rate"],
                color=PALETTE[4], alpha=0.3, s=8)
axes[0].set_xlabel("Engine RPM (normalised)", fontsize=11)
axes[0].set_ylabel("Fuel Flow Rate (normalised)", fontsize=11)
axes[0].set_title("RPM vs Fuel Flow Rate", fontsize=12, fontweight="bold")
# binned average
bins     = pd.cut(df["engine_rpm"], bins=20)
bin_mean = df.groupby(bins, observed=True)["fuel_flow_rate"].mean()
bin_mid  = [iv.mid for iv in bin_mean.index]
axes[1].bar(range(len(bin_mid)), bin_mean.values, color=PALETTE[0], width=0.8)
axes[1].set_xlabel("RPM Band (low → high)", fontsize=11)
axes[1].set_ylabel("Mean Fuel Flow Rate", fontsize=11)
axes[1].set_title("Average Fuel Flow by RPM Band", fontsize=12, fontweight="bold")
axes[1].set_xticks([])
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_rpm_vs_flow.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 05_rpm_vs_flow.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 6. TIME-SERIES FUEL FLOW (first 500 readings)
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
sample  = df.head(500)
ax.plot(sample["timestamp"], sample["fuel_flow_rate"],
        color=PALETTE[0], linewidth=0.9, alpha=0.85)
ax.fill_between(sample["timestamp"], sample["fuel_flow_rate"],
                alpha=0.15, color=PALETTE[0])
ax.set_xlabel("Time", fontsize=11)
ax.set_ylabel("Fuel Flow Rate (normalised)", fontsize=11)
ax.set_title("Fuel Flow Rate — Time Series (first 500 readings)", fontsize=13, fontweight="bold")
ax.xaxis.set_major_locator(ticker.MaxNLocator(8))
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_time_series.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 06_time_series.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 7. SYSTEM EFFICIENCY DISTRIBUTION (Box-plots)
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# boxplots
axes[0].boxplot(
    [df[c].dropna().values for c in NUMERIC],
    labels=[c.replace("_", "\n") for c in NUMERIC],
    patch_artist=True,
    boxprops=dict(facecolor="#DBEAFE", color=PALETTE[0]),
    medianprops=dict(color="#DC2626", linewidth=2),
)
axes[0].set_title("Box Plots — All Features", fontsize=12, fontweight="bold")
axes[0].tick_params(axis="x", labelsize=8)
# violin: system efficiency
axes[1].violinplot(df["system_efficiency"].dropna(), showmedians=True)
axes[1].set_title("System Efficiency Distribution", fontsize=12, fontweight="bold")
axes[1].set_ylabel("System Efficiency (normalised)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_boxplot_violin.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 07_boxplot_violin.png saved")


# ─────────────────────────────────────────────────────────────────────────────
# 8. PAIRPLOT (subset of key features)
# ─────────────────────────────────────────────────────────────────────────────
pair_cols = ["fuel_flow_rate", "engine_rpm", "engine_load", "temperature", "fuel_pressure"]
pair_df   = df[pair_cols].sample(500, random_state=42)
pair_fig  = sns.pairplot(pair_df, diag_kind="kde", plot_kws={"alpha": 0.3, "s": 8},
                          diag_kws={"fill": True})
pair_fig.fig.suptitle("Pairplot — Key Fuel System Variables (n=500)", y=1.01,
                       fontsize=13, fontweight="bold")
pair_fig.savefig(os.path.join(PLOT_DIR, "08_pairplot.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("[✓] 08_pairplot.png saved")

print(f"\n[EDA complete]  All charts saved to → {PLOT_DIR}")
