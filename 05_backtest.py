import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy
from config import FORECASTS_FILE, RESULTS, MODELS, MODEL_NAMES, LEVELS


def kupiec(hits, p):
    n, x = len(hits), int(hits.sum())
    pi = x / n
    lr = -2 * ((xlogy(n - x, 1 - p) + xlogy(x, p)) - (xlogy(n - x, 1 - pi) + xlogy(x, pi)))
    return lr, stats.chi2.sf(lr, 1)


def christoffersen(hits):
    h = hits.astype(int).to_numpy()
    prev, curr = h[:-1], h[1:]
    n00 = np.sum((prev == 0) & (curr == 0))
    n01 = np.sum((prev == 0) & (curr == 1))
    n10 = np.sum((prev == 1) & (curr == 0))
    n11 = np.sum((prev == 1) & (curr == 1))
    pi01 = n01 / (n00 + n01)
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = -2 * (ll_null - ll_alt)
    return lr, stats.chi2.sf(lr, 1), pi01, pi11


def longest_run(hits):
    runs = hits.astype(int).groupby((hits != hits.shift()).cumsum()).sum()
    return int(runs.max())


def basel_zone(count):
    return "green" if count <= 4 else ("amber" if count <= 9 else "red")


fc = pd.read_csv(FORECASTS_FILE, index_col=0, parse_dates=True)

rows, exceptions = [], pd.DataFrame(index=fc.index)
for m in MODELS:
    for lvl, p in LEVELS.items():
        hits = fc["loss"] > fc[f"{m}_VaR{lvl}"]
        exceptions[f"{m}_{lvl}"] = hits
        lr_uc, p_uc = kupiec(hits, p)
        lr_ind, p_ind, pi01, pi11 = christoffersen(hits)
        lr_cc = lr_uc + lr_ind
        p_cc = stats.chi2.sf(lr_cc, 2)
        es_ratio = (fc.loc[hits, "loss"] / fc.loc[hits, f"{m}_ES{lvl}"]).mean()
        rows.append({
            "model": m,
            "model_name": MODEL_NAMES[m],
            "level": f"{lvl}%",
            "days": len(hits),
            "expected": round(p * len(hits), 1),
            "observed": int(hits.sum()),
            "expected_rate": p,
            "observed_rate": hits.mean(),
            "obs_to_exp": hits.mean() / p,
            "kupiec_lr": lr_uc,
            "kupiec_p": p_uc,
            "christ_ind_lr": lr_ind,
            "christ_ind_p": p_ind,
            "p_exc_after_no_exc": pi01,
            "p_exc_after_exc": pi11,
            "cond_cov_lr": lr_cc,
            "cond_cov_p": p_cc,
            "longest_run": longest_run(hits),
            "loss_to_es_on_exceptions": es_ratio,
            "verdict": "pass" if p_cc > 0.05 else "reject",
        })

summary = pd.DataFrame(rows)

red_share = {}
for m in MODELS:
    count250 = exceptions[f"{m}_99"].astype(int).rolling(250).sum().dropna()
    red_share[m] = {
        "share_green": (count250 <= 4).mean(),
        "share_amber": ((count250 > 4) & (count250 <= 9)).mean(),
        "share_red": (count250 > 9).mean(),
        "max_250d_exceptions": int(count250.max()),
        "latest_250d_exceptions": int(count250.iloc[-1]),
        "latest_zone": basel_zone(count250.iloc[-1]),
    }
traffic = pd.DataFrame(red_share).T

yearly = exceptions.groupby(exceptions.index.year).sum()

pd.set_option("display.width", 200)
print(summary[["model", "level", "expected", "observed", "obs_to_exp", "kupiec_p",
               "christ_ind_p", "cond_cov_p", "longest_run", "loss_to_es_on_exceptions",
               "verdict"]].round(3).to_string(index=False))
print(traffic.round(3))

summary.to_csv(RESULTS / "backtest_summary.csv", index=False)
traffic.to_csv(RESULTS / "basel_traffic_light.csv")
exceptions.to_csv(RESULTS / "exceptions_daily.csv")
yearly.to_csv(RESULTS / "exceptions_by_year.csv")
