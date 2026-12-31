# Pod risk desk: a multi-manager platform simulator

## 1. Project overview
Treats strategies as pods, puts their P&L on one basis, allocates capital with
fractional Kelly, nets positions, enforces limits and writes risk and investor reports.

## 2. Real-world use case
Central risk teams at multi-manager platforms (Citadel and Millennium are publicly
known for central oversight) decide how much each team may risk. This is an
educational model, not a description of either firm's methods.

## 3. APIs and data
- Yahoo Finance through `yfinance` (prices, volume). Unofficial; can fail or rate-limit.
- FRED `DTB3` CSV (T-bill rate). No key needed.
- Your positions: `data/positions.csv` with `date,pod,ticker,weight`. The weight is
  a fraction of pod capital decided at that close. Each date is a full snapshot.
  Use US-listed, USD tickers. Without a file, four ETF demo pods are used.

## 4. Libraries
cvxpy, pandas, NumPy, DuckDB, pydantic, Streamlit, Plotly, yfinance, pytest.

## 5. Structure
    app.py            dashboard
    run.py            command line reports
    pods/config.py    validated limits
    pods/data.py      data, demo pods, DuckDB
    pods/engine.py    P&L, shrinkage, allocation, stops, backtest
    pods/report.py    orchestration, limit monitor, reports
    tests/            unit tests

## 6. Build and run (Replit)
1. Upload the folder to a Python Repl.
2. `pip install -r requirements.txt`
3. `pytest -q` (use `python -m pytest -q` if imports fail)
4. `python run.py --demo` to check the wiring offline, then `python run.py`
5. Press Run for the dashboard.
6. Your pods: `python run.py --positions data/positions.csv` (command line only).

## 7. Cleaning and features
Short price gaps are forward-filled (3 days), never backfilled. History is trimmed
to the common window. ADV is a lagged 60-day median; T-bills are lagged one day.
Signals are lagged one day. P&L is net of trading and borrow costs.

## 8. Models
- **Shrunk Sharpe:** `SR * tau² / (tau² + SE²)`, pulling noisy estimates toward zero.
- **Correlation:** sample matrix blended with identity at a fixed intensity.
- **Allocation:** maximize `mu'w - w'Σw / (2k)` with `k` the Kelly fraction, subject to
  volatility, pod size, netted gross and per-asset ADV limits.
- **Crowding:** holdings overlap plus positive correlation, deducted from expected Sharpe.
- **Marginal risk:** `Σw / σ`; component contribution is `w` times that.
- **Liquidity-adjusted VaR:** VaR scaled by liquidation days plus exit cost.
- **Stops:** 5% drawdown halves a pod, 10% stops it. Re-entry needs a cooling period and
  positive paper P&L, then probation. An 8% firm drawdown halves all risk.

## 9. Dashboard
Limit monitor, capital flow diagram, correlation matrix, capital versus risk, net
exposure, growth, firm drawdown, allocation history, downloadable reports.

## 10. Performance metrics
CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, VaR, expected shortfall,
and a block-bootstrap interval for the effect of stops.

## 11. Talking about this project (assumed meaning of "garding your project")
Explain why shrinkage matters, why capital weight differs from risk weight, and how
you avoided look-ahead. Say plainly where it is weak: demo pods share assets; fixed
thresholds were not optimized out of sample; no market impact, fees, margin or
taxes; vol limits are forecasts, so realized risk can exceed them; an ADV clip is
assumed tradable even when reducing a position quickly may not be.

## 12. Results and resume bullets
No results are quoted here. Run on real data and report what you see, including
if stops hurt. Do not tune thresholds until they look good.
- Built a multi-strategy allocation engine with cvxpy using shrunk Sharpe ratios,
  fractional Kelly, netted leverage and liquidity limits.
- Implemented lagged drawdown controls and tested them with a block bootstrap.
- Delivered a Streamlit risk dashboard, DuckDB storage and automated reports.

## 13. Upgrades
Ledoit-Wolf covariance, square-root market impact, factor exposure limits, stress
scenarios, walk-forward threshold selection, scheduled daily runs.
