# VaR, Expected Shortfall and Risk Model Backtesting

Building and validating one-day Value at Risk (VaR) and Expected Shortfall (ES) models for a $100m multi-asset portfolio, then testing out of sample when and why they fail.

**Two-page report:** [report/risk_report.pdf](report/risk_report.pdf) | **Dashboard:** `streamlit run app.py`

## Key findings

- Portfolio returns are far from normal: excess kurtosis 14.6, Jarque-Bera p < 0.001, and 48 days with losses beyond 3 standard deviations against about 7 expected. 30 of those 48 days fell in 2008-09.
- Normal-based models understate tail risk where it matters. Full-sample 99% ES is $2.08m under normality against $3.53m historically.
- Out of sample (4,508 days, Feb 2008 to Dec 2025), parametric and Monte Carlo 99% VaR were breached 99 and 98 times against 45 expected. Historical simulation was breached 69 times, with 20 in 2008 alone.
- **Filtered historical simulation (FHS)** performed best: 61 exceptions, shortest breach runs, ES consistent with realised breach losses, and it never entered the Basel red zone. It still fails the formal 99% tests at the 5% level, mainly because exceptions cluster.
- 2022 was a correlation failure, not a volatility spike: the stock-Treasury correlation turned from -0.40 to +0.19, and covariance-based models recorded 5x the expected exceptions.

![99% VaR vs realised losses](charts/var_vs_losses.png)

## Portfolio and data

| Asset class | ETF | Weight |
|---|---|---|
| US equities | SPY | 1/6 |
| Developed ex-US equities | EFA | 1/6 |
| US Treasuries (7-10y) | IEF | 1/6 |
| US investment-grade corporate bonds | LQD | 1/6 |
| Broad commodities | DBC | 1/6 |
| US REITs | VNQ | 1/6 |

Daily total returns (dividends included) from the CRSP Daily Stock File via WRDS, 6 Feb 2006 to 31 Dec 2025 (5,008 trading days). The start date is set by DBC's first return, and every ETF had to exist by early 2006 so that a 500-day window ends before the 2008 crisis. Weights are held constant (daily rebalancing).

Cleaning: one PERMNO per ticker confirmed; three identical duplicate ETF-date rows dropped; sample starts on the first day all six ETFs have a return. Raw CRSP data is licensed and not included; place the WRDS extract at `data/crsp_daily_6etfs_2006_2025.csv` to reproduce.

## Methodology

**Models** (one-day horizon, 95% and 99%):

| Model | How VaR / ES is estimated |
|---|---|
| Historical simulation (HS) | Empirical quantile and tail mean of the last 500 portfolio returns |
| Parametric (PAR) | Normal distribution with the window's mean and standard deviation |
| Monte Carlo (MC) | 10,000 draws per day from a multivariate normal fitted to the six ETFs' window means and covariance |
| EWMA | Normal with RiskMetrics volatility, lambda = 0.94, zero mean |
| Filtered HS (FHS) | Window returns standardised by EWMA volatility, rescaled by today's EWMA volatility |

**No look-ahead.** Each forecast for day *t* uses only days *t*-500 to *t*-1. The first forecast is 1 Feb 2008; a check recomputes it by hand from the preceding 500 days.

**Validation:**
- Kupiec proportion-of-failures test (is the breach rate right?)
- Christoffersen independence test (do breaches cluster?)
- Christoffersen conditional coverage (both together)
- Basel traffic light on a rolling 250-day window (green 0-4, amber 5-9, red 10+)
- Loss/ES ratio on breach days as a simple ES adequacy check
- Crisis windows: GFC (Sep 2008 - Jun 2009), COVID (Feb - Jun 2020), 2022 stock-bond sell-off. Measured exceptions, days for VaR to double, and VaR on the worst day.

**Risk limits ($100m, FHS):** 99% VaR limit $2.5m with an 80% early warning, 99% ES limit $3.5m, plus escalation triggers for losses beyond ES, clustered exceptions and backtest zone changes.

## Results

| 99% VaR model | Exceptions (exp. 45) | Kupiec p | Independence p | Cond. coverage p | Time in red zone |
|---|---|---|---|---|---|
| Parametric | 99 | 0.000 | 0.000 | 0.000 | 16.5% |
| Monte Carlo | 98 | 0.000 | 0.000 | 0.000 | 16.4% |
| EWMA | 87 | 0.000 | 0.002 | 0.000 | 5.2% |
| Historical simulation | 69 | 0.001 | 0.000 | 0.000 | 9.6% |
| **Filtered HS** | **61** | **0.024** | **0.001** | **0.000** | **0.0%** |

![Crisis periods](charts/crisis_periods.png)

Full tables are in `results/`: `backtest_summary.csv`, `stress_periods.csv`, `stress_correlations.csv`, `basel_traffic_light.csv`, `breach_log.csv`, `var_limit_episodes.csv`.

## Limitations

- FHS is pro-cyclical: VaR jumped to 4.5x the limit in 2020 and drops low after calm spells. A floor or slower decay should be tested.
- No model anticipates a change in the sign of the stock-bond correlation; VaR needs to be paired with stress scenarios.
- Static weights, no transaction costs or liquidity horizon; ETFs proxy for asset classes.
- One-day horizon; ES assessed with a loss/ES ratio rather than a formal ES backtest.

## Repository structure

```
scripts/
  config.py              settings and paths
  01_build_returns.py    data checks, cleaning, portfolio returns
  02_distribution.py     volatility, skewness, kurtosis, normality, extreme days
  03_var_es.py           full-sample VaR and ES (HS, parametric, Monte Carlo)
  04_rolling_var.py      rolling 500-day forecasts for five models
  05_backtest.py         exceptions, Kupiec, Christoffersen, Basel traffic light
  06_stress_periods.py   2008, 2020, 2022 analysis and correlations
  07_risk_limits.py      limit framework, breach episodes, escalation log
  08_charts.py           figures
  run_all.py             runs 01-08 in order
app.py                   Streamlit dashboard
results/                 output tables
charts/                  figures
report/risk_report.pdf   two-page risk report
```

## How to run

```
pip install -r requirements.txt
python scripts/run_all.py
streamlit run app.py
```
