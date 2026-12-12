# ESG Climate Leaders Index: Machine Learning Models

**`climate_leaders_index_regression.ipynb`**: models the level of the **CLIMATE_LEADERS_IDX** from market and sustainability variables.

| Model | Test R² | Test MAPE |
|---|---|---|
| Linear regression | 0.957 | 10.0% |
| Lasso | 0.949 | 10.1% |
| Decision tree | 0.932 | 13.9% |
| Random Forest (GridSearchCV) | 0.947 | 11.5% |
| XGBoost | 0.965 | 5.7% |

Includes EDA, correlation analysis, standardization, hyperparameter tuning, **SHAP** feature importance and a model-comparison chart. XGBoost has the best test error, but its training fit is near-perfect, which points to overfitting. The linear model is more stable.

**`esg_anomaly_trading_pipeline.py`**: end-to-end pipeline covering anomaly detection (Isolation Forest, LOF, One-Class SVM), regime detection (K-Means), cointegration, ARIMA/VAR predictability tests, next-day return prediction with Random Forest / Gradient Boosting, a backtested trading strategy, and mean-variance and risk-parity allocations. *By default it runs on synthetic prices; replace the data block with real prices to use it.*
