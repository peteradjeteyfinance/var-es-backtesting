from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"

RAW_FILE = DATA / "crsp_daily_6etfs_2006_2025.csv"
RETURNS_FILE = DATA / "returns_daily_clean.csv"
FORECASTS_FILE = RESULTS / "rolling_forecasts.csv"

ETFS = ["DBC", "EFA", "IEF", "LQD", "SPY", "VNQ"]
PORTFOLIO_VALUE = 100_000_000
WINDOW = 500
LEVELS = {"95": 0.05, "99": 0.01}
LAMBDA = 0.94
N_SIMS = 10_000
SEED = 42
MODELS = ["HS", "PAR", "MC", "EWMA", "FHS"]
MODEL_NAMES = {
    "HS": "Historical simulation",
    "PAR": "Parametric (normal)",
    "MC": "Monte Carlo (normal)",
    "EWMA": "EWMA normal",
    "FHS": "Filtered historical simulation",
}
CRISES = {
    "GFC 2008": ("2008-09-01", "2009-06-30"),
    "COVID 2020": ("2020-02-20", "2020-06-30"),
    "Stock-bond 2022": ("2022-01-03", "2022-12-30"),
}

for folder in (DATA, RESULTS, CHARTS):
    folder.mkdir(exist_ok=True)
