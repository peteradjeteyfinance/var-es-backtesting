from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent / "results"
MODEL_NAMES = {
    "FHS": "Filtered historical simulation",
    "HS": "Historical simulation",
    "PAR": "Parametric (normal)",
    "MC": "Monte Carlo (normal)",
    "EWMA": "EWMA normal",
}
LOSS, LINE, ES_LINE, EXC = "#b5b5b5", "#257de0", "#6a4ce2", "#dc3c3d"
SCALE = 100_000_000

st.set_page_config(page_title="Portfolio VaR monitor", layout="wide")


@st.cache_data
def load():
    fc = pd.read_csv(RESULTS / "rolling_forecasts.csv", index_col=0, parse_dates=True)
    bt = pd.read_csv(RESULTS / "backtest_summary.csv")
    tl = pd.read_csv(RESULTS / "basel_traffic_light.csv", index_col=0)
    stress = pd.read_csv(RESULTS / "stress_periods.csv")
    corr = pd.read_csv(RESULTS / "stress_correlations.csv")
    mon = pd.read_csv(RESULTS / "risk_monitoring_daily.csv", index_col=0, parse_dates=True)
    log = pd.read_csv(RESULTS / "breach_log.csv", parse_dates=["date"])
    episodes = pd.read_csv(RESULTS / "var_limit_episodes.csv")
    limits = pd.read_csv(RESULTS / "risk_limits_summary.csv", index_col=0)["value"]
    return fc, bt, tl, stress, corr, mon, log, episodes, limits


fc, bt, tl, stress, corr, mon, log, episodes, limits = load()

st.title("Multi-asset portfolio: VaR, Expected Shortfall and backtesting")
st.caption("Equal-weight SPY, EFA, IEF, LQD, DBC, VNQ. $100m notional. "
           "One-day forecasts from a rolling 500-day window, Feb 2008 to Dec 2025. Source: CRSP via WRDS.")

with st.sidebar:
    model = st.selectbox("Model", list(MODEL_NAMES), format_func=lambda m: MODEL_NAMES[m])
    level = st.radio("Confidence level", ["99", "95"], horizontal=True)
    start, end = st.slider(
        "Date range",
        min_value=fc.index[0].date(), max_value=fc.index[-1].date(),
        value=(pd.Timestamp("2019-06-01").date(), fc.index[-1].date()),
    )

view = fc.loc[str(start):str(end)]
df = pd.DataFrame({
    "date": view.index,
    "loss": view["loss"] * SCALE,
    "VaR": view[f"{model}_VaR{level}"] * SCALE,
    "ES": view[f"{model}_ES{level}"] * SCALE,
})
df["exception"] = df["loss"] > df["VaR"]

latest = fc.iloc[-1]
row = bt[(bt["model"] == model) & (bt["level"] == f"{level}%")].iloc[0]
zone = tl.loc[model, "latest_zone"]
c = st.columns(5)
c[0].metric(f"Latest {level}% VaR", f"${latest[f'{model}_VaR{level}'] * SCALE / 1e6:,.2f}m")
c[1].metric(f"Latest {level}% ES", f"${latest[f'{model}_ES{level}'] * SCALE / 1e6:,.2f}m")
c[2].metric("Exceptions in view", f"{int(df['exception'].sum())}",
            f"expected {len(df) * (0.01 if level == '99' else 0.05):.1f}", delta_color="off")
c[3].metric("Full-period exceptions", f"{row['observed']} / {row['expected']:.0f} expected")
c[4].metric("Basel zone (last 250 days, 99%)", zone.capitalize())

tab1, tab2, tab3, tab4 = st.tabs(["Daily VaR and losses", "Model validation", "Stress periods", "Limits and breaches"])

with tab1:
    base = alt.Chart(df).encode(x=alt.X("date:T", title=None))
    tip = [alt.Tooltip("date:T"), alt.Tooltip("loss:Q", format="$,.0f"),
           alt.Tooltip("VaR:Q", format="$,.0f"), alt.Tooltip("ES:Q", format="$,.0f")]
    bars = base.mark_bar(color=LOSS, size=1.5).encode(
        y=alt.Y("loss:Q", title="Daily loss / risk (USD)", axis=alt.Axis(format="$,.2s")), tooltip=tip)
    var_line = base.mark_line(color=LINE, strokeWidth=2).encode(y="VaR:Q", tooltip=tip)
    es_line = base.mark_line(color=ES_LINE, strokeWidth=1.2, strokeDash=[4, 3]).encode(y="ES:Q", tooltip=tip)
    dots = base.transform_filter("datum.exception").mark_circle(color=EXC, size=45).encode(y="loss:Q", tooltip=tip)
    st.altair_chart((bars + var_line + es_line + dots).properties(height=380).interactive(bind_y=False),
                    width="stretch")
    st.caption(f"Grey bars: realised daily loss. Blue: {level}% VaR. Purple dashed: {level}% ES. Red: exceptions.")

with tab2:
    st.subheader("Statistical validation, full out-of-sample period (4,508 days)")
    show = bt[["model_name", "level", "expected", "observed", "observed_rate", "kupiec_p",
               "christ_ind_p", "cond_cov_p", "longest_run", "loss_to_es_on_exceptions", "verdict"]].rename(columns={
        "model_name": "Model", "level": "Level", "expected": "Expected", "observed": "Observed",
        "observed_rate": "Breach rate", "kupiec_p": "Kupiec p", "christ_ind_p": "Independence p",
        "cond_cov_p": "Cond. coverage p", "longest_run": "Longest run",
        "loss_to_es_on_exceptions": "Loss / ES on breaches", "verdict": "Verdict (5%)"})
    st.dataframe(show.style.format({"Breach rate": "{:.2%}", "Kupiec p": "{:.3f}", "Independence p": "{:.3f}",
                                    "Cond. coverage p": "{:.3f}", "Loss / ES on breaches": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.subheader("Basel traffic light, rolling 250 days at 99%")
    st.dataframe(tl.rename(index=MODEL_NAMES).style.format({
        "share_green": "{:.0%}", "share_amber": "{:.0%}", "share_red": "{:.0%}"}), width="stretch")
    exc = (fc["loss"].to_frame().assign(VaR=fc[f"{model}_VaR99"]))
    count = (exc["loss"] > exc["VaR"]).astype(int).rolling(250).sum().dropna().rename("exceptions").reset_index()
    count.columns = ["date", "exceptions"]
    bands = pd.DataFrame({"lo": [0, 4.5, 9.5], "hi": [4.5, 9.5, 30], "zone": ["green", "amber", "red"]})
    band = alt.Chart(bands).mark_rect(opacity=0.12).encode(
        y="lo:Q", y2="hi:Q", color=alt.Color("zone:N", scale=alt.Scale(
            domain=["green", "amber", "red"], range=["#0aac23", "#fbb315", "#dc3c3d"]), legend=None))
    line = alt.Chart(count).mark_line(color=LINE, strokeWidth=2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("exceptions:Q", title="99% exceptions, last 250 days"),
        tooltip=["date:T", "exceptions:Q"])
    st.altair_chart((band + line).properties(height=260), width="stretch")

with tab3:
    st.subheader("Model behaviour in crises (99% VaR)")
    s = stress[["crisis", "model", "trading_days", "exceptions_99", "expected_99", "exceptions_first_20_days",
                "peak_to_before", "days_to_double", "worst_loss_usd", "worst_loss_date", "var99_on_worst_day_usd"]]
    st.dataframe(s.style.format({"peak_to_before": "{:.1f}x", "days_to_double": "{:.0f}",
                                 "worst_loss_usd": "${:,.0f}", "var99_on_worst_day_usd": "${:,.0f}"}, na_rep="never"),
                 hide_index=True, width="stretch")
    st.subheader("Diversification under stress")
    st.dataframe(corr.style.format("{:.2f}", subset=corr.columns[1:]), hide_index=True, width="stretch")
    st.caption("2022: the stock-Treasury correlation turned positive, so bonds stopped offsetting equity losses.")

with tab4:
    st.subheader("Illustrative limits on the $100m portfolio (Filtered HS model)")
    l = st.columns(4)
    l[0].metric("99% VaR limit", f"${float(limits['var99_limit_usd']) / 1e6:.1f}m")
    l[1].metric("Early warning", f"${float(limits['var_warning_usd']) / 1e6:.1f}m (80%)")
    l[2].metric("99% ES limit", f"${float(limits['es99_limit_usd']) / 1e6:.1f}m")
    l[3].metric("Latest VaR utilisation", f"{float(limits['latest_utilisation']):.0%}")
    m = mon.loc[str(start):str(end)].rename_axis("date").reset_index()
    util = alt.Chart(m).mark_line(color=LINE, strokeWidth=1.6).encode(
        x=alt.X("date:T", title=None), y=alt.Y("var_utilisation:Q", title="VaR limit utilisation", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("var_utilisation:Q", format=".0%"),
                 alt.Tooltip("var99_usd:Q", format="$,.0f")])
    rules = alt.Chart(pd.DataFrame({"y": [0.8, 1.0]})).mark_rule(strokeDash=[4, 3], color="#666666").encode(y="y:Q")
    st.altair_chart((util + rules).properties(height=260), width="stretch")
    st.subheader("Limit breach episodes")
    st.dataframe(episodes.style.format({"peak_var_usd": "${:,.0f}", "peak_utilisation": "{:.0%}",
                                        "worst_loss_usd": "${:,.0f}"}), hide_index=True, width="stretch")
    st.subheader("Escalation log")
    kinds = st.multiselect("Event type", sorted(log["event"].unique()), default=sorted(log["event"].unique()))
    lv = log[log["event"].isin(kinds) & log["date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    st.dataframe(lv.sort_values("date", ascending=False), hide_index=True, width="stretch")
