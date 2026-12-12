# Finance Analytics Portfolio

**Andrés Saldívar Nieto** · Finance student, Tecnológico de Monterrey

Selected Python and R projects in risk management, credit analysis, sustainable finance and banking data. Each folder has its own notebook or script with the full code and results.

| # | Project | Topic | Tools |
|---|---|---|---|
| 01 | [Value at Risk & Backtesting](01-value-at-risk-backtesting) | Market risk: historical, parametric and Monte Carlo VaR for an AAPL/AMZN/NFLX portfolio, rolling backtest and Kupiec test | Python, pandas, yfinance, SciPy |
| 02 | [Corporate Credit Default Prediction](02-credit-default-prediction) | Credit risk: predicting 3-year default from financial ratios and ESG data | Python, scikit-learn, PCA, logistic regression, Random Forest |
| 03 | [ESG Climate Leaders Index: ML Models](03-esg-climate-index-ml) | Sustainable finance: modeling an ESG index with machine learning, anomaly detection and a backtested strategy | Python, XGBoost, Random Forest, SHAP, statsmodels |
| 04 | [Bank Customer Data Analysis (R)](04-bank-customer-analysis-r) | Banking analytics: cleaning and analyzing a bank's customer database (team project) | R, tidyverse, readxl, ggplot2 |

## Highlights

- **VaR:** 95% daily VaR of about 3.2% (~US$32k on a US$1M portfolio). The historical VaR passes the backtest (55 exceptions vs. 50 expected, Kupiec p = 0.50).
- **Credit default:** compared logistic regression and Random Forest on a highly imbalanced dataset (600 firms). Logistic regression reached an AUC of 0.83.
- **ESG index:** linear regression explains about 96% of the index's variance on test data (R² = 0.956); compared Lasso, decision trees, Random Forest, Gradient Boosting, XGBoost and SVR.

---
*Academic projects. Course datasets are not included in this repository; notebooks are shown with their saved outputs.*
