import pandas as pd
from config import FORECASTS_FILE, RESULTS, PORTFOLIO_VALUE

MODEL = "FHS"
VAR_LIMIT = 2_500_000
VAR_WARNING = 0.80 * VAR_LIMIT
ES_LIMIT = 3_500_000
BACKTEST_WINDOW = 250

fc = pd.read_csv(FORECASTS_FILE, index_col=0, parse_dates=True)

mon = pd.DataFrame(index=fc.index)
mon["pnl_usd"] = fc["return"] * PORTFOLIO_VALUE
mon["loss_usd"] = fc["loss"] * PORTFOLIO_VALUE
mon["var99_usd"] = fc[f"{MODEL}_VaR99"] * PORTFOLIO_VALUE
mon["es99_usd"] = fc[f"{MODEL}_ES99"] * PORTFOLIO_VALUE
mon["var95_usd"] = fc[f"{MODEL}_VaR95"] * PORTFOLIO_VALUE
mon["var_utilisation"] = mon["var99_usd"] / VAR_LIMIT
mon["es_utilisation"] = mon["es99_usd"] / ES_LIMIT
mon["exception"] = mon["loss_usd"] > mon["var99_usd"]
mon["loss_beyond_es"] = mon["loss_usd"] > mon["es99_usd"]
mon["exceptions_250d"] = mon["exception"].astype(int).rolling(BACKTEST_WINDOW, min_periods=1).sum()
mon["exceptions_5d"] = mon["exception"].astype(int).rolling(5, min_periods=1).sum()

mon["var_status"] = "green"
mon.loc[mon["var99_usd"] >= VAR_WARNING, "var_status"] = "amber"
mon.loc[mon["var99_usd"] > VAR_LIMIT, "var_status"] = "red"
mon["model_zone"] = pd.cut(mon["exceptions_250d"], [-1, 4, 9, 1e9], labels=["green", "amber", "red"]).astype(str)

events = []
prev = mon.shift(1)
for day, row in mon.iterrows():
    p = prev.loc[day]
    if row["var_status"] == "red" and p["var_status"] != "red":
        events.append((day, "VaR limit breach", f"99% VaR ${row.var99_usd:,.0f} vs limit ${VAR_LIMIT:,.0f}",
                       "Notify CRO same day; PM to reduce risk or request temporary limit increase"))
    elif row["var_status"] == "amber" and p["var_status"] == "green":
        events.append((day, "VaR early warning", f"utilisation {row.var_utilisation:.0%}",
                       "Risk manager reviews positions and drivers with PM"))
    if row["es99_usd"] > ES_LIMIT and not p["es99_usd"] > ES_LIMIT:
        events.append((day, "ES limit breach", f"99% ES ${row.es99_usd:,.0f} vs limit ${ES_LIMIT:,.0f}",
                       "Escalate tail-risk exposure; run stress scenarios"))
    if row["loss_beyond_es"]:
        events.append((day, "Loss beyond ES", f"loss ${row.loss_usd:,.0f} vs ES ${row.es99_usd:,.0f}",
                       "Immediate investigation: P&L attribution and data check"))
    elif row["exception"]:
        events.append((day, "VaR exception", f"loss ${row.loss_usd:,.0f} vs VaR ${row.var99_usd:,.0f}",
                       "Log exception; explain driver in daily risk report"))
    if row["exceptions_5d"] >= 2 and row["exception"]:
        events.append((day, "Clustered exceptions", f"{int(row.exceptions_5d)} exceptions in 5 days",
                       "Investigate whether model is lagging volatility"))
    if row["model_zone"] != p["model_zone"] and row["model_zone"] in ("amber", "red"):
        events.append((day, f"Backtest {row.model_zone} zone", f"{int(row.exceptions_250d)} exceptions in 250 days",
                       "Model validation review" if row["model_zone"] == "amber" else "Escalate to model risk committee"))

log = pd.DataFrame(events, columns=["date", "event", "detail", "action"])

red = mon["var_status"] == "red"
episodes = []
for _, grp in mon[red].groupby((~red).cumsum()[red]):
    episodes.append({
        "start": grp.index[0].date(),
        "end": grp.index[-1].date(),
        "days_over_limit": len(grp),
        "peak_var_usd": grp["var99_usd"].max(),
        "peak_utilisation": grp["var_utilisation"].max(),
        "worst_loss_usd": grp["loss_usd"].max(),
        "exceptions": int(grp["exception"].sum()),
    })
episodes = pd.DataFrame(episodes)

summary = pd.Series({
    "model": MODEL,
    "var99_limit_usd": VAR_LIMIT,
    "var_warning_usd": VAR_WARNING,
    "es99_limit_usd": ES_LIMIT,
    "days_monitored": len(mon),
    "days_green": int((mon["var_status"] == "green").sum()),
    "days_amber": int((mon["var_status"] == "amber").sum()),
    "days_over_var_limit": int(red.sum()),
    "days_over_es_limit": int((mon["es99_usd"] > ES_LIMIT).sum()),
    "var_limit_episodes": len(episodes),
    "var_exceptions": int(mon["exception"].sum()),
    "losses_beyond_es": int(mon["loss_beyond_es"].sum()),
    "latest_var_usd": mon["var99_usd"].iloc[-1],
    "latest_es_usd": mon["es99_usd"].iloc[-1],
    "latest_utilisation": mon["var_utilisation"].iloc[-1],
    "latest_model_zone": mon["model_zone"].iloc[-1],
})

print(summary.to_string())
print(log["event"].value_counts().to_string())
print(episodes.round(0).to_string(index=False))

mon.to_csv(RESULTS / "risk_monitoring_daily.csv")
log.to_csv(RESULTS / "breach_log.csv", index=False)
episodes.to_csv(RESULTS / "var_limit_episodes.csv", index=False)
summary.to_csv(RESULTS / "risk_limits_summary.csv", header=["value"])
