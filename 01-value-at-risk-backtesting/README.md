# Value at Risk & Backtesting

Daily 95% VaR for a US$1,000,000 portfolio of **AAPL (60%), AMZN (32%) and NFLX (8%)**, July 2018 to July 2023, using Yahoo Finance prices.

**Methods**
1. **Historical VaR:** 5th percentile of observed returns
2. **Parametric VaR:** normal distribution, `VaR = -(μ - z·σ)`
3. **Monte Carlo VaR:** 10,000 simulated returns
4. **Backtesting:** rolling 250-day window, exception count and **Kupiec POF test**

**Results**

| Method | Daily VaR 95% | US$ | Backtest exceptions (expected 50 of 1,005 days) | Kupiec p-value |
|---|---|---|---|---|
| Historical | 3.23% | $32,339 | 55 | 0.50 |
| Parametric | 3.14% | $31,389 | 60 | 0.17 |
| Monte Carlo | 3.16% | $31,586 | 60 | 0.17 |

None of the three models is rejected at the 5% level. The normal-based methods produce more exceptions because they understate the fat tails of tech stocks.

**Run it:** `pip install yfinance pandas numpy scipy matplotlib`, then open `var_backtesting.ipynb`.
