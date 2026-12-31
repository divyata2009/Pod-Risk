"""CLI: python run.py [--demo] [--positions data/positions.csv]"""
import argparse
import logging
from pathlib import Path

from pods.report import run_platform

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
p = argparse.ArgumentParser()
p.add_argument("--demo", action="store_true", help="synthetic data")
p.add_argument("--positions", help="CSV: date,pod,ticker,weight")
a = p.parse_args()
try:
    res = run_platform(demo=a.demo, positions_csv=a.positions)
except (RuntimeError, ValueError, OSError) as exc:
    raise SystemExit(f"Run failed: {exc}")
out = Path("reports")
out.mkdir(exist_ok=True)
(out / "risk_report.md").write_text(res["risk_report"])
(out / "investor_letter.md").write_text(res["letter"])
print(res["metrics"].round(4))
