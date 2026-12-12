
"""
ESG Anomaly & Trading Pipeline
Standalone script to run in Jupyter Lab or as a .py file.
- Generates synthetic price data for provided tickers (2021-01-01 to 2023-12-29)
- Performs EDA, anomaly detection, regime detection, cointegration tests
- Runs predictability tests (ARIMA, VAR)
- Trains RandomForest and GradientBoosting to predict next-day returns of CLIMATE_LEADERS_IDX
- Builds a simple strategy and backtests it
- Performs example mean-variance and risk-parity portfolio allocations

Notes:
- Replace the synthetic data block with your CSV loader to use real data.
- Requires: numpy, pandas, matplotlib, scikit-learn, statsmodels, scipy
- Run in Jupyter Lab to see plots inline.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import coint
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ------------------ SETTINGS & TICKERS ------------------
tickers = [
"CLIMATE_LEADERS_IDX","ESG_1","ESG_3","GREENBOND_5","SOLAR_3","HYDRO_3","HYDRO_2","HYDRO_1","EV_1",
"SOLAR_5","LOWCARBON_IDX","EV_EQ","WATER_1","GREEN_BOND_A","BATTERY_EQ","RECYCLING_EQ","GREENBOND_1",
"GREENBOND_2","ESG_2","SOLAR_1","GREEN_BOND_B","SOLAR_2","WIND_5","EV_3","BATTERY_3","SOLAR_EQ",
"GREENBOND_4","EV_2","WATER_EQ","BATTERY_2","ESG_IDX","RECYCLING_1","WIND_EQ","WIND_2","HYDRO_EQ",
"RECYCLING_2","WATER_2","WIND_4","AGRI_2","GREEN_BOND_C","AGRI_SUST_EQ","IMPACT_MICRO_IDX","SOLAR_4",
"WIND_1","WIND_3","BATTERY_1","AGRI_1","GREENBOND_3","IMPACT_1"
]

start = pd.to_datetime("2021-01-01 00:00:00")
end   = pd.to_datetime("2023-12-29 00:00:00")
dates = pd.date_range(start=start, end=end, freq='B')  # business days

# ------------------ SYNTHETIC DATA (replace with real data loader) ------------------
np.random.seed(42)
def simulate_prices(dates, tickers):
    n = len(dates)
    n_assets = len(tickers)
    dt = 1/252
    n_factors = 6
    factor_returns = np.random.normal(loc=0.0002, scale=0.01, size=(n, n_factors))
    loadings = np.random.normal(size=(n_assets, n_factors)) * 0.5
    idiosyncratic = np.random.normal(scale=0.02, size=(n, n_assets))
    returns = factor_returns.dot(loadings.T) + idiosyncratic * np.sqrt(dt)
    returns = returns * 0.5
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    df = pd.DataFrame(prices, index=dates, columns=tickers)
    return df.abs()

# To use real data, replace the following line with something like:
# prices = pd.read_csv('your_file.csv', parse_dates=['date'], index_col='date')
prices = simulate_prices(dates, tickers)

# ------------------ RETURNS & EDA ------------------
returns = prices.pct_change().dropna()

print("Data summary:")
print("Date range:", prices.index.min(), "to", prices.index.max())
print("Number of assets:", len(prices.columns))
print("Prices head:")
print(prices.iloc[:3, :6].round(3))

# Descriptive stats
desc = returns.describe().T
desc['skew'] = returns.skew()
desc['kurtosis'] = returns.kurtosis()
print("\nReturns descriptive stats (first 10 tickers):")
print(desc.iloc[:10])

# Correlation heatmap
corr = returns.corr()
plt.figure(figsize=(12,10))
plt.imshow(corr, aspect='auto', cmap='RdYlBu_r')
plt.title("Correlation matrix (heatmap)")
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.index)
plt.tight_layout()
plt.show()

# ------------------ ANOMALY DETECTION ------------------
X = returns.fillna(0).values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

iso = IsolationForest(contamination=0.01, random_state=42)
iso_labels = iso.fit_predict(Xs)
iso_score = -iso.decision_function(Xs)

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
lof_labels = lof.fit_predict(Xs)
lof_score = -lof.negative_outlier_factor_

ocsvm = OneClassSVM(nu=0.01, kernel="rbf", gamma='scale')
ocsvm.fit(Xs)
ocsvm_labels = ocsvm.predict(Xs)
ocsvm_score = -ocsvm.decision_function(Xs)

pca = PCA(n_components=10)
X_pca = pca.fit_transform(Xs)
X_rec = pca.inverse_transform(X_pca)
pca_recon_error = np.mean((Xs - X_rec)**2, axis=1)

anomaly_df = pd.DataFrame({
    'iso_label': iso_labels,
    'iso_score': iso_score,
    'lof_label': lof_labels,
    'lof_score': lof_score,
    'ocsvm_label': ocsvm_labels,
    'ocsvm_score': ocsvm_score,
    'pca_recon_error': pca_recon_error
}, index=returns.index)

anomaly_df['anomaly_score'] = stats.zscore(anomaly_df[['iso_score','lof_score','ocsvm_score','pca_recon_error']].fillna(0).mean(axis=1))
anomaly_days = anomaly_df[anomaly_df['anomaly_score'] > 2.0]
print(f"Detected anomaly days: {len(anomaly_days)} (score > 2)")
print(anomaly_days.head())

plt.figure(figsize=(12,3))
plt.plot(anomaly_df.index, anomaly_df['anomaly_score'])
plt.title("Overall anomaly score over time")
plt.axhline(2.0, linestyle='--', color='red')
plt.tight_layout()
plt.show()

# ------------------ REGIME DETECTION (KMeans on PCA components) ------------------
pca2 = PCA(n_components=5)
pc = pca2.fit_transform(Xs)
kmeans = KMeans(n_clusters=3, random_state=42).fit(pc)
regimes = pd.Series(kmeans.labels_, index=returns.index, name='regime')

plt.figure(figsize=(12,2))
plt.plot(regimes.index, regimes.values)
plt.title("Detected market regime (integer label)")
plt.tight_layout()
plt.show()

# ------------------ COINTEGRATION TESTS ------------------
pairs_to_test = []
def safe_pick(a,b):
    if a in prices.columns and b in prices.columns:
        pairs_to_test.append((a,b))
safe_pick("SOLAR_EQ","SOLAR_1")
safe_pick("EV_EQ","BATTERY_EQ")
safe_pick("GREENBOND_1","GREENBOND_2")
safe_pick("WIND_EQ","WIND_1")

print("\\nCointegration tests (t-stat, p-value) for sample pairs:")
coint_results = {}
for a,b in pairs_to_test:
    try:
        score, pvalue, _ = coint(prices[a].dropna(), prices[b].dropna())
        coint_results[(a,b)] = (score, pvalue)
        print(f"{a} & {b}: t-stat={score:.3f}, p-value={pvalue:.4f}")
    except Exception as e:
        print("cointegration test failed for", a, b, e)

# ------------------ PREDICTABILITY / EMH TESTS ------------------
target = 'CLIMATE_LEADERS_IDX'
if target in returns.columns:
    ts = returns[target].dropna()
    ar1 = sm.tsa.ARIMA(ts, order=(1,0,0)).fit()
    print(f"\\nAR(1) parameters for {target}:")
    print(ar1.params)
    print("AR(1) AIC:", ar1.aic)

vars_candidates = [c for c in ['ESG_IDX','SOLAR_EQ','EV_EQ','GREENBOND_1'] if c in returns.columns]
if len(vars_candidates) >= 2:
    var_data = returns[vars_candidates].dropna()
    model_var = VAR(var_data)
    res_var = model_var.fit(maxlags=5, ic='aic')
    print("\\nVAR summary (selected):")
    print(res_var.summary())

rolling_vol = returns.std(axis=1).rolling(window=21).mean()
plt.figure(figsize=(12,3))
plt.plot(rolling_vol.index, rolling_vol.values)
plt.title("Cross-sectional rolling volatility (21-day mean of asset vol)")
plt.tight_layout()
plt.show()

# ------------------ FEATURE ENGINEERING ------------------
def add_lag_features(df_returns, lags=[1,2,3]):
    X = pd.DataFrame(index=df_returns.index)
    groups = {
        'solar': [c for c in df_returns.columns if 'SOLAR' in c],
        'wind' : [c for c in df_returns.columns if 'WIND' in c],
        'ev'   : [c for c in df_returns.columns if c.startswith('EV') or 'EV_' in c],
        'greenbond':[c for c in df_returns.columns if 'GREENBOND' in c or 'GREEN_BOND' in c],
        'battery':[c for c in df_returns.columns if 'BATTERY' in c],
        'water':[c for c in df_returns.columns if 'WATER' in c],
        'recycling':[c for c in df_returns.columns if 'RECYCLING' in c],
        'esg':[c for c in df_returns.columns if 'ESG' in c],
        'agri':[c for c in df_returns.columns if 'AGRI' in c],
    }
    for gname, cols in groups.items():
        if len(cols)==0:
            continue
        group_mean = df_returns[cols].mean(axis=1).rename(f'{gname}_mean')
        group_std  = df_returns[cols].std(axis=1).rename(f'{gname}_std')
        X = X.join(group_mean).join(group_std)
        for lag in lags:
            X[f'{gname}_mean_lag{lag}'] = group_mean.shift(lag)
            X[f'{gname}_std_lag{lag}'] = group_std.shift(lag)
    X = X.join(anomaly_df['anomaly_score']).join(regimes.rename('regime'))
    X = X.fillna(0)
    return X

X = add_lag_features(returns)
y = returns[target].shift(-1).reindex(X.index)

data_ml = X.join(y.rename('y')).dropna()
print("\\nML dataset shape:", data_ml.shape)
print("Feature sample:")
print(data_ml.iloc[:3,:8])

# ------------------ TRAIN ML MODELS ------------------
features = [c for c in data_ml.columns if c != 'y']
tscv = TimeSeriesSplit(n_splits=5)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
gb = GradientBoostingRegressor(n_estimators=200, random_state=42)

def tscv_score(model, X, y):
    scores = []
    for train_idx, test_idx in tscv.split(X):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])
        scores.append(mean_squared_error(y.iloc[test_idx], preds))
    return np.mean(scores), np.std(scores)

rf_mse_mean, rf_mse_std = tscv_score(rf, data_ml[features], data_ml['y'])
gb_mse_mean, gb_mse_std = tscv_score(gb, data_ml[features], data_ml['y'])
print("\\nTime-series CV MSEs:")
print(f"RandomForest MSE mean/std: {rf_mse_mean:.6f} / {rf_mse_std:.6f}")
print(f"GradBoost   MSE mean/std: {gb_mse_mean:.6f} / {gb_mse_std:.6f}")

rf.fit(data_ml[features], data_ml['y'])
gb.fit(data_ml[features], data_ml['y'])
data_ml['pred_rf'] = rf.predict(data_ml[features])
data_ml['pred_gb'] = gb.predict(data_ml[features])

# ------------------ SIGNALS & STRATEGY ------------------
thr = data_ml['pred_rf'].std() * 0.5
data_ml['signal'] = 0
data_ml.loc[data_ml['pred_rf'] > thr, 'signal'] = 1
data_ml.loc[data_ml['pred_rf'] < -thr, 'signal'] = -1

strat_returns = data_ml['signal'] * returns[target].reindex(data_ml.index)
strat_returns = strat_returns.fillna(0)
bench_returns = returns[target].reindex(data_ml.index).fillna(0)

def performance_stats(returns_ts, trading_days=252):
    ann_ret = (1+returns_ts).prod()**(trading_days/len(returns_ts)) - 1
    ann_vol = returns_ts.std() * np.sqrt(trading_days)
    sharpe = ann_ret / ann_vol if ann_vol>0 else np.nan
    cum = (1+returns_ts).cumprod()
    peak = cum.cummax()
    drawdown = (cum - peak) / peak
    maxdd = drawdown.min()
    return {'ann_return':ann_ret, 'ann_vol':ann_vol, 'sharpe':sharpe, 'max_drawdown': maxdd, 'cum_return': cum.iloc[-1]-1}

perf_strat = performance_stats(strat_returns)
perf_bench = performance_stats(bench_returns)

print("\\nStrategy performance (RF signal):")
print(perf_strat)
print("\\nBenchmark performance (buy-and-hold target):")
print(perf_bench)

plt.figure(figsize=(12,5))
plt.plot((1+strat_returns).cumprod(), label='RF Strategy')
plt.plot((1+bench_returns).cumprod(), label='Benchmark (target)')
plt.legend()
plt.title("Cumulative returns - Strategy vs Benchmark")
plt.tight_layout()
plt.show()

# ------------------ PORTFOLIO OPTIMIZATION ------------------
alloc_universe = [c for c in ['SOLAR_EQ','WIND_EQ','EV_EQ','GREENBOND_1','WATER_EQ'] if c in returns.columns]
if len(alloc_universe) >= 2:
    mu = returns[alloc_universe].mean() * 252
    Sigma = returns[alloc_universe].cov() * 252
    inv_sigma = np.linalg.pinv(Sigma.values)
    ones = np.ones(len(mu))
    w_tan = inv_sigma.dot(mu.values)
    w_tan = w_tan / ones.dot(w_tan)
    w_tan = pd.Series(w_tan, index=alloc_universe)
    print("\\nMean-variance tangency weights (approx):")
    print(w_tan.round(4))
    vol = returns[alloc_universe].std() * np.sqrt(252)
    w_rp = (1/vol) / (1/vol).sum()
    w_rp = pd.Series(w_rp.values, index=alloc_universe)
    print("\\nRisk-parity weights (inverse volatility):")
    print(w_rp.round(4))
    port_returns_tan = returns[alloc_universe].dot(w_tan)
    port_returns_rp  = returns[alloc_universe].dot(w_rp)
    perf_tan = performance_stats(port_returns_tan.dropna())
    perf_rp  = performance_stats(port_returns_rp.dropna())
    print("\\nTangency portfolio performance:")
    print(perf_tan)
    print("\\nRisk-parity portfolio performance:")
    print(perf_rp)
    plt.figure(figsize=(12,5))
    plt.plot((1+port_returns_tan).cumprod(), label='Tangency Portfolio')
    plt.plot((1+port_returns_rp).cumprod(), label='Risk-Parity Portfolio')
    plt.legend()
    plt.title("Portfolio backtest (constant weights)")
    plt.tight_layout()
    plt.show()
else:
    print("\\nNot enough assets in alloc universe for portfolio optimization demo.")

# ------------------ FINAL NOTES ------------------
print("\\n--- Report summary ---")
print("Anomaly detection produced suspicious days (anomaly_score > 2).")
print("Regime detection produced integer regime labels (3 clusters).")
print("Cointegration tests shown for selected pairs - p-value < 0.05 indicates potential cointegration.")
print("ARIMA/VAR models give evidence if returns are predictable (compare AIC & coefficients).")
print("RandomForest and GradientBoosting were trained to predict next-day returns of the target (CV MSE reported).")
print("A simple strategy using RF predictions produced strategy vs benchmark performance summary above.  Use transaction costs and slippage in real deployment.")

print("\\nRecommended next steps to productionize:")
print("1) Replace synthetic data with your real price series for all tickers.")
print("2) Add transaction cost model and realistic constraints (position limits, turnover limits).")
print("3) Use more robust model validation (walk-forward, nested CV).")
print("4) Consider LSTM or XGBoost if available and tested.  Consider proper autoencoder (tensorflow/keras) to improve anomaly detection.")
print("5) Add sentiment inputs, news, and macro variables to improve explainability and performance.")

# End of script
