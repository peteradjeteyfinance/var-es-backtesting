import pandas as pd
from config import FORECASTS_FILE, RETURNS_FILE, RESULTS, MODELS, CRISES, PORTFOLIO_VALUE

fc = pd.read_csv(FORECASTS_FILE, index_col=0, parse_dates=True)

rows = []
for crisis, (start, end) in CRISES.items():
    period = fc.loc[start:end]
    before = fc.loc[:start].iloc[-2]
    worst_day = period["loss"].idxmax()
    for m in MODELS:
        var99 = period[f"{m}_VaR99"]
        hits = period["loss"] > var99
        first20 = hits.iloc[:20].sum()
        doubled = var99[var99 >= 2 * before[f"{m}_VaR99"]]
        days_to_double = period.index.get_loc(doubled.index[0]) if len(doubled) else None
        peak_day = var99.idxmax()
        rows.append({
            "crisis": crisis,
            "model": m,
            "trading_days": len(period),
            "exceptions_99": int(hits.sum()),
            "expected_99": round(0.01 * len(period), 1),
            "exceptions_first_20_days": int(first20),
            "exceptions_95": int((period["loss"] > period[f"{m}_VaR95"]).sum()),
            "var99_before_usd": before[f"{m}_VaR99"] * PORTFOLIO_VALUE,
            "var99_peak_usd": var99.max() * PORTFOLIO_VALUE,
            "peak_to_before": var99.max() / before[f"{m}_VaR99"],
            "days_to_double": days_to_double,
            "days_to_peak": period.index.get_loc(peak_day),
            "worst_loss_usd": period["loss"].max() * PORTFOLIO_VALUE,
            "worst_loss_date": worst_day.date(),
            "var99_on_worst_day_usd": var99.loc[worst_day] * PORTFOLIO_VALUE,
            "es99_on_worst_day_usd": period.loc[worst_day, f"{m}_ES99"] * PORTFOLIO_VALUE,
            "avg_shortfall_on_exceptions_usd": ((period["loss"] - var99)[hits].mean() * PORTFOLIO_VALUE) if hits.any() else 0.0,
        })

stress = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(stress[["crisis", "model", "trading_days", "exceptions_99", "expected_99",
              "exceptions_first_20_days", "peak_to_before", "days_to_double",
              "worst_loss_usd", "var99_on_worst_day_usd"]].round(2).to_string(index=False))
stress.to_csv(RESULTS / "stress_periods.csv", index=False)

returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
corr_rows = []
for crisis, (start, end) in CRISES.items():
    period = returns.loc[start:end]
    prior = returns.loc[:start].iloc[-501:-1]
    corr_rows.append({
        "crisis": crisis,
        "spy_ief_corr_prior_500d": prior["SPY"].corr(prior["IEF"]),
        "spy_ief_corr_crisis": period["SPY"].corr(period["IEF"]),
        "spy_lqd_corr_prior_500d": prior["SPY"].corr(prior["LQD"]),
        "spy_lqd_corr_crisis": period["SPY"].corr(period["LQD"]),
        "portfolio_return": (1 + period["portfolio"]).prod() - 1,
        "portfolio_ann_vol": period["portfolio"].std() * 252 ** 0.5,
    })
corr = pd.DataFrame(corr_rows)
print(corr.round(3).to_string(index=False))
corr.to_csv(RESULTS / "stress_correlations.csv", index=False)

rolling_corr = returns["SPY"].rolling(60).corr(returns["IEF"]).rename("spy_ief_corr_60d")
rolling_corr.dropna().to_csv(RESULTS / "rolling_stock_bond_corr.csv")
