import pandas as pd
from config import RAW_FILE, RETURNS_FILE, ETFS

raw = pd.read_csv(RAW_FILE)

checks = raw.groupby("Ticker").agg(
    rows=("DlyRet", "size"),
    first_date=("DlyCalDt", "min"),
    last_date=("DlyCalDt", "max"),
    permnos=("PERMNO", "nunique"),
    missing=("DlyRet", lambda s: s.isna().sum()),
)
print(checks)

dupes = raw[raw.duplicated(subset=["Ticker", "DlyCalDt"], keep=False)]
print(f"Duplicate ETF-date rows: {len(dupes)}")
clean = raw.drop_duplicates(subset=["Ticker", "DlyCalDt"])

returns = clean.pivot(index="DlyCalDt", columns="Ticker", values="DlyRet")[ETFS].dropna()
returns.index = pd.to_datetime(returns.index)
returns["portfolio"] = returns[ETFS].mean(axis=1)

print(f"Clean sample: {returns.index[0].date()} to {returns.index[-1].date()}, {len(returns)} days")
returns.to_csv(RETURNS_FILE)
