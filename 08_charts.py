import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from config import FORECASTS_FILE, RETURNS_FILE, RESULTS, CHARTS, CRISES, PORTFOLIO_VALUE, MODEL_NAMES

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GREY, INK, MUTED, RED = "#b5b5b5", "#191919", "#666666", "#dc3c3d"
COLORS = {"HS": BLUE, "PAR": ORANGE, "FHS": AQUA, "EWMA": VIOLET}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.6, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.titlecolor": INK, "savefig.dpi": 200,
})

fc = pd.read_csv(FORECASTS_FILE, index_col=0, parse_dates=True)
returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
m = PORTFOLIO_VALUE / 1e6


def money(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}m")


fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True)
for ax, model in zip(axes, ["HS", "FHS"]):
    loss = fc["loss"] * m
    var = fc[f"{model}_VaR99"] * m
    hits = loss > var
    ax.bar(fc.index, loss.clip(lower=0), width=1.5, color=GREY, label="Daily loss")
    ax.plot(fc.index, var, color=COLORS[model], lw=1.4, label="99% VaR forecast")
    ax.scatter(fc.index[hits], loss[hits], s=12, color=RED, zorder=3, label=f"Exception ({hits.sum()})")
    ax.set_title(f"{MODEL_NAMES[model]}: 99% VaR vs realised loss on $100m")
    money(ax)
    ax.legend(loc="upper center", ncol=3)
axes[1].set_ylim(0, 12)
fig.tight_layout()
fig.savefig(CHARTS / "var_vs_losses.png")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, (name, (start, end)) in zip(axes, CRISES.items()):
    p = fc.loc[pd.Timestamp(start) - pd.Timedelta(days=45):end]
    ax.bar(p.index, (p["loss"] * m).clip(lower=0), width=1, color=GREY, label="Daily loss")
    for model in ["HS", "PAR", "FHS"]:
        ax.plot(p.index, p[f"{model}_VaR99"] * m, color=COLORS[model], lw=1.4, label=f"{model} 99% VaR")
    ax.axvline(pd.Timestamp(start), color=MUTED, lw=0.8, ls="--")
    ax.set_title(name)
    money(ax)
    ax.tick_params(axis="x", labelrotation=45)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(CHARTS / "crisis_periods.png")
plt.close(fig)

bt = pd.read_csv(RESULTS / "backtest_summary.csv")
b99 = bt[bt["level"] == "99%"].set_index("model").loc[["PAR", "MC", "EWMA", "HS", "FHS"]]
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.barh(b99.index, b99["observed"], color=BLUE, height=0.55)
ax.axvline(b99["expected"].iloc[0], color=INK, lw=1.2, ls="--")
ax.text(b99["expected"].iloc[0] + 1, 4.35, "expected 45", color=INK, fontsize=8)
for i, (obs, p) in enumerate(zip(b99["observed"], b99["kupiec_p"])):
    ax.text(obs + 1, i, f"{obs}  (Kupiec p={p:.3f})", va="center", fontsize=8, color=INK)
ax.set_xlim(0, 125)
ax.set_title("99% VaR exceptions, Feb 2008 to Dec 2025 (4,508 days)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(CHARTS / "exceptions_vs_expected.png")
plt.close(fig)

exc = pd.read_csv(RESULTS / "exceptions_daily.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(10, 3))
ax.axhspan(0, 4.5, color="#0aac23", alpha=0.08)
ax.axhspan(4.5, 9.5, color="#fbb315", alpha=0.12)
ax.axhspan(9.5, 30, color=RED, alpha=0.08)
for model in ["HS", "PAR", "FHS"]:
    ax.plot(exc.index, exc[f"{model}_99"].astype(int).rolling(250).sum(), color=COLORS[model], lw=1.4, label=MODEL_NAMES[model])
left = pd.Timestamp("2008-03-01")
ax.set_xlim(left, exc.index[-1] + pd.Timedelta(days=60))
for y, label in [(2, "Green"), (7, "Amber"), (14, "Red")]:
    ax.text(left + pd.Timedelta(days=20), y, label, color=MUTED, fontsize=8)
ax.set_ylim(0, 30)
ax.set_title("Rolling 250-day count of 99% VaR exceptions (Basel traffic light)")
ax.legend(loc="upper right", ncol=3)
fig.tight_layout()
fig.savefig(CHARTS / "traffic_light.png")
plt.close(fig)

corr = pd.read_csv(RESULTS / "rolling_stock_bond_corr.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(10, 2.8))
ax.plot(corr.index, corr.iloc[:, 0], color=BLUE, lw=1.1)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_title("60-day correlation, US equities (SPY) vs Treasuries (IEF)")
fig.tight_layout()
fig.savefig(CHARTS / "stock_bond_correlation.png")
plt.close(fig)

port = returns["portfolio"]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(port * 100, bins=200, density=True, color=GREY, label="Portfolio daily returns")
x = np.linspace(-8, 8, 400)
ax.plot(x, stats.norm.pdf(x, port.mean() * 100, port.std() * 100), color=ORANGE, lw=1.6, label="Normal, same mean and sd")
ax.set_yscale("log")
ax.set_ylim(1e-4, 2)
ax.set_xlabel("Daily return (%)")
ax.set_title("Fat tails: return distribution vs normal (log scale)")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(CHARTS / "distribution_vs_normal.png")
plt.close(fig)
print("Charts saved to", CHARTS)
