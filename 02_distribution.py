import numpy as np
import pandas as pd
from scipy import stats
from config import RETURNS_FILE, RESULTS, ETFS

returns = pd.read_csv(RETURNS_FILE, index_col=0, parse_dates=True)
cols = ETFS + ["portfolio"]


def describe(r):
    z = (r - r.mean()) / r.std()
    jb = stats.jarque_bera(r)
    return pd.Series({
        "ann_return": (1 + r).prod() ** (252 / len(r)) - 1,
        "ann_vol": r.std() * np.sqrt(252),
        "skew": r.skew(),
        "excess_kurtosis": r.kurt(),
        "worst_day": r.min(),
        "days_below_3sd": int((z < -3).sum()),
        "normal_expected_below_3sd": len(r) * stats.norm.cdf(-3),
        "jarque_bera": jb.statistic,
        "jb_pvalue": jb.pvalue,
    })


summary = pd.DataFrame({c: describe(returns[c]) for c in cols}).T
print(summary.round(4))
summary.to_csv(RESULTS / "distribution_summary.csv")

port = returns["portfolio"]
cutoff = port.mean() - 3 * port.std()
by_year = port[port < cutoff].groupby(port[port < cutoff].index.year).size()
print(by_year)
by_year.rename("days_below_3sd").to_csv(RESULTS / "extreme_days_by_year.csv")
