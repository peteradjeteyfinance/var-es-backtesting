import numpy as np
import pandas as pd
from scipy import stats
from config import RETURNS_FILE, FORECASTS_FILE, ETFS, WINDOW, LEVELS, LAMBDA, N_SIMS, SEED

returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
port = returns["portfolio"]
n = len(port)

out = pd.DataFrame(index=port.index)
out["return"] = port
out["loss"] = -port

z = {lvl: stats.norm.ppf(a) for lvl, a in LEVELS.items()}
es_mult = {lvl: stats.norm.pdf(z[lvl]) / a for lvl, a in LEVELS.items()}


def tail_mean(w, a):
    return w[w <= np.quantile(w, a)].mean()


# Historical simulation and parametric normal on the trailing window.
# shift(1): the estimate for day t uses days t-WINDOW to t-1 only.
roll = port.rolling(WINDOW)
mu = roll.mean().shift(1)
sd = roll.std().shift(1)
for lvl, a in LEVELS.items():
    out[f"HS_VaR{lvl}"] = -roll.quantile(a).shift(1)
    out[f"HS_ES{lvl}"] = -roll.apply(tail_mean, raw=True, args=(a,)).shift(1)
    out[f"PAR_VaR{lvl}"] = -(mu + z[lvl] * sd)
    out[f"PAR_ES{lvl}"] = -(mu - sd * es_mult[lvl])

# EWMA variance: sigma2[t] = lambda * sigma2[t-1] + (1 - lambda) * r[t-1]^2
r = port.to_numpy()
sigma2 = np.empty(n)
sigma2[0] = r[:WINDOW].var(ddof=1)
for t in range(1, n):
    sigma2[t] = LAMBDA * sigma2[t - 1] + (1 - LAMBDA) * r[t - 1] ** 2
ewma_sd = pd.Series(np.sqrt(sigma2), index=port.index)
out["EWMA_vol"] = ewma_sd
for lvl in LEVELS:
    out[f"EWMA_VaR{lvl}"] = -z[lvl] * ewma_sd
    out[f"EWMA_ES{lvl}"] = ewma_sd * es_mult[lvl]

# Filtered historical simulation: historical shocks rescaled to today's EWMA volatility.
std_resid = port / ewma_sd
z_roll = std_resid.rolling(WINDOW)
for lvl, a in LEVELS.items():
    out[f"FHS_VaR{lvl}"] = -z_roll.quantile(a).shift(1) * ewma_sd
    out[f"FHS_ES{lvl}"] = -z_roll.apply(tail_mean, raw=True, args=(a,)).shift(1) * ewma_sd

# Monte Carlo: multivariate normal fitted to each trailing window of the six ETFs.
rng = np.random.default_rng(SEED)
x = returns[ETFS].to_numpy()
mc = {f"MC_{m}{lvl}": np.full(n, np.nan) for m in ("VaR", "ES") for lvl in LEVELS}
for t in range(WINDOW, n):
    w = x[t - WINDOW:t]
    sim = rng.multivariate_normal(w.mean(axis=0), np.cov(w, rowvar=False), N_SIMS).mean(axis=1)
    for lvl, a in LEVELS.items():
        line = np.quantile(sim, a)
        mc[f"MC_VaR{lvl}"][t] = -line
        mc[f"MC_ES{lvl}"][t] = -sim[sim <= line].mean()
for col, vals in mc.items():
    out[col] = vals

out = out.iloc[WINDOW:].copy()
assert out.notna().all().all()

first = out.index[0]
history = port[port.index < first].tail(WINDOW)
assert len(history) == WINDOW
assert np.isclose(out.loc[first, "HS_VaR99"], -history.quantile(0.01))

print(f"Forecasts: {len(out)} days, {out.index[0].date()} to {out.index[-1].date()}")
print(out.filter(like="VaR99").describe().round(4))
out.to_csv(FORECASTS_FILE)
