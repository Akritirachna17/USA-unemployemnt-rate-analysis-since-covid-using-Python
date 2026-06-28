"""
ECON 294A Final Project
Forecasting the US Unemployment Rate (FRED series UNRATE), Mar 2020 - May 2026
Compares: (1) Naive baseline, (2) Autoregressive linear regression, (3) Random Forest.
Deps: pip install numpy pandas matplotlib scikit-learn statsmodels
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")

# =====================================================================
# 1. DATA: load, clean, interpolate the single missing month
# =====================================================================
df = pd.read_csv("FRED.csv", parse_dates=["observation_date"])
df = df.rename(columns={"observation_date": "Date", "UNRATE": "Rate"})
df["Rate"] = df["Rate"].interpolate(method="linear")   # fill Oct-2025 gap
df = df.set_index("Date")
print(f"Observations: {len(df)}  ({df.index.min().date()} to {df.index.max().date()})")
print(df["Rate"].describe().round(2).to_string())

# =====================================================================
# 2. FEATURE CONSTRUCTION: lagged values + rolling stats
#    (the heart of turning a time series into a supervised problem)
# =====================================================================
d = df.copy()
for L in [1, 2, 3, 12]:                       # 1-3 month + seasonal 12-month lags
    d[f"lag{L}"] = d["Rate"].shift(L)
d["roll3"]  = d["Rate"].shift(1).rolling(3).mean()   # recent 3-mo average
d["change"] = d["Rate"].shift(1) - d["Rate"].shift(2)  # last month's change
d = d.dropna()

FEATURES = ["lag1", "lag2", "lag3", "lag12", "roll3", "change"]
X = d[FEATURES].values
y = d["Rate"].values

# =====================================================================
# 3. TRAIN/TEST SPLIT (chronological 80/20 - never shuffle a time series)
# =====================================================================
split = int(len(d) * 0.80)
X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]
dates_te = d.index[split:]
print(f"\nTrain: {len(X_tr)} months | Test: {len(X_te)} months")

# =====================================================================
# 4. MODELS
# =====================================================================
# (1) Naive: tomorrow = today (last observed value = lag1)
naive_pred = d["lag1"].values[split:]

# (2) Autoregressive linear regression
lin = LinearRegression().fit(X_tr, y_tr)
lin_pred = lin.predict(X_te)

# (3) Random Forest (captures nonlinearities)
rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42).fit(X_tr, y_tr)
rf_pred = rf.predict(X_te)

# =====================================================================
# 5. EVALUATION
# =====================================================================
def scores(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    return rmse, mae

results = {}
for name, pred in [("Naive", naive_pred), ("Linear AR", lin_pred), ("Random Forest", rf_pred)]:
    rmse, mae = scores(y_te, pred)
    results[name] = (rmse, mae)

print("\n=== TEST-SET PERFORMANCE ===")
print(f"{'Model':<16}{'RMSE':>10}{'MAE':>10}")
for name, (rmse, mae) in results.items():
    print(f"{name:<16}{rmse:>10.4f}{mae:>10.4f}")

# Linear regression coefficients (interpretability)
print("\nLinear AR coefficients:")
for f, c in zip(FEATURES, lin.coef_):
    print(f"  {f:<8}{c:>8.3f}")

# =====================================================================
# 6. FIGURES
# =====================================================================
# Fig 1: full series with COVID spike annotated
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(df.index, df["Rate"], color="#1E3A8A", lw=2)
ax.scatter(df["Rate"].idxmax(), df["Rate"].max(), color="crimson", zorder=5)
ax.annotate(f"COVID peak\n{df['Rate'].max()}%", xy=(df["Rate"].idxmax(), df["Rate"].max()),
            xytext=(20, -10), textcoords="offset points", color="crimson", fontsize=10)
ax.set_title("US Unemployment Rate (UNRATE), 2020-2026", fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)")
fig.tight_layout(); fig.savefig("fig1_series.png", dpi=150)

# Fig 2: ACF + PACF (justifies the lag features)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(df["Rate"].dropna(), ax=a1, lags=20, title="Autocorrelation (ACF)")
plot_pacf(df["Rate"].dropna(), ax=a2, lags=20, title="Partial Autocorrelation (PACF)")
fig.tight_layout(); fig.savefig("fig2_acf_pacf.png", dpi=150)

# Fig 3: forecasts vs actual on the test set
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(d.index[:split], y_tr, color="gray", lw=1.5, label="Train (actual)")
ax.plot(dates_te, y_te, color="black", lw=2.5, label="Test (actual)")
ax.plot(dates_te, lin_pred, "--", color="#1E88E5", lw=2, label="Linear AR")
ax.plot(dates_te, rf_pred, "--", color="#43A047", lw=2, label="Random Forest")
ax.plot(dates_te, naive_pred, ":", color="orange", lw=2, label="Naive")
ax.axvline(dates_te[0], color="red", ls=":", alpha=0.6)
ax.set_title("Forecast Comparison on Test Set", fontsize=14, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)"); ax.legend(loc="best")
fig.tight_layout(); fig.savefig("fig3_forecasts.png", dpi=150)

# Fig 4: Random Forest feature importance
fig, ax = plt.subplots(figsize=(8, 4))
order = np.argsort(rf.feature_importances_)
ax.barh(np.array(FEATURES)[order], rf.feature_importances_[order], color="#43A047")
ax.set_title("Random Forest Feature Importance", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance")
fig.tight_layout(); fig.savefig("fig4_importance.png", dpi=150)

print("\nSaved: fig1_series.png, fig2_acf_pacf.png, fig3_forecasts.png, fig4_importance.png")
