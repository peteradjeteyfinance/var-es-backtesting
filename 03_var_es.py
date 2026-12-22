import numpy as np
import pandas as pd
from scipy import stats
from config import RETURNS_FILE, RESULTS, ETFS, LEVELS, SEED, PORTFOLIO_VALUE

returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
port = returns["portfolio"]
mu, sigma = port.mean(), port.std()

rng = np.random.default_rng(SEED)
sims = rng.multivariate_normal(returns[ETFS].mean(), returns[ETFS].cov(), 100_000)
sim_port = sims.mean(axis=1)

rows = {}
for lvl, a in LEVELS.items():
    q = port.quantile(a)
    z = stats.norm.ppf(a)
    mc_line = np.quantile(sim_port, a)
    rows[lvl] = {
        "Historical": (-q, -port[port <= q].mean()),
        "Parametric": (-(mu + z * sigma), -(mu - sigma * stats.norm.pdf(z) / a)),
        "Monte Carlo": (-mc_line, -sim_port[sim_port <= mc_line].mean()),
    }

summary = pd.DataFrame({
    f"{m}{lvl}": {method: vals[i] for method, vals in rows[lvl].items()}
    for lvl in LEVELS for i, m in enumerate(["VaR", "ES"])
})[["VaR95", "VaR99", "ES95", "ES99"]]
summary["ES99/VaR99"] = summary["ES99"] / summary["VaR99"]

print(summary.round(4))
print((summary[["VaR95", "VaR99", "ES95", "ES99"]] * PORTFOLIO_VALUE).round(0))
summary.to_csv(RESULTS / "full_sample_var_es.csv")
