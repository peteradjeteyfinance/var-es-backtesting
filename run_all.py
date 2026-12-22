import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for step in ["01_build_returns", "02_distribution", "03_var_es", "04_rolling_var",
             "05_backtest", "06_stress_periods", "07_risk_limits", "08_charts"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(here / f"{step}.py"), run_name="__main__")
