"""Orchestration, limit monitor, daily risk report and investor letter."""
import numpy as np
import pandas as pd

from . import data, engine
from .config import Config


def run_platform(cfg=None, demo=False, positions_csv=None):
    cfg = cfg or Config()
    pos = data.read_positions(positions_csv) if positions_csv else None
    tickers = sorted(pos.ticker.unique()) if pos is not None else data.ETFS
    px, adv, rf = data.load_market(tickers, cfg.start, demo)
    signals = (data.align_positions(pos, px.index, tickers)
               if pos is not None else data.demo_signals(px))
    on = engine.backtest(signals, px, adv, rf, cfg, True)
    off = engine.backtest(signals, px, adv, rf, cfg, False)

    # Current risk snapshot, built from the latest held book.
    sr, corr, vol, cov = engine.estimate(on["pod_returns"].tail(cfg.lookback), cfg)
    w = on["weights"].iloc[-1].to_numpy()
    comp, sigma = engine.risk_contribution(w, cov)
    pods = pd.DataFrame({
        "capital_weight": w, "shrunk_sharpe": sr, "annual_vol": vol,
        "marginal_risk": cov @ w / sigma if sigma > 1e-12 else 0.0,
        "risk_contribution": comp, "crowding": engine.crowding(on["book"], corr),
        "state": on["states"].iloc[-1]})

    h = on["positions"].iloc[-1]
    notional = h.abs() * cfg.capital
    dtl = notional / (cfg.participation * adv.iloc[-1])
    daily = (h * px.pct_change().tail(cfg.lookback)).sum(axis=1)
    var = 2.326 * daily.std()
    # Scale VaR to the liquidation horizon and add half-spread exit cost.
    lvar = var * np.sqrt(max(dtl.max(), 1)) + h.abs().sum() * cfg.cost_bps / 1e4
    checks = [("Gross leverage", h.abs().sum(), cfg.max_leverage),
              ("Forecast vol", sigma, cfg.target_vol),
              ("Max days to liquidate", dtl.max(), cfg.liquidation_days),
              ("Firm drawdown", -engine.drawdown(on["returns"]).iloc[-1], cfg.firm_dd),
              ("Largest pod weight", w.max(), cfg.max_pod)]
    limits = pd.DataFrame(checks, columns=["limit", "value", "maximum"])
    limits["usage"] = limits.value / limits.maximum
    limits["status"] = np.select([limits.usage > 1.001, limits.usage > 0.8],
                                 ["BREACH", "WARNING"], "OK")
    table = pd.DataFrame({
        "With stops": engine.metrics(on["returns"], on["rf"]),
        "No stops": engine.metrics(off["returns"], off["rf"])})
    res = dict(on=on, off=off, cfg=cfg, pods=pods, corr=corr, limits=limits,
               metrics=table, lvar=lvar, var=var, demo=demo, exposure=h,
               ci=engine.bootstrap_diff(on["returns"], off["returns"], on["rf"]))
    res["risk_report"], res["letter"] = risk_report(res), investor_letter(res)
    data.persist({"firm": on["returns"].to_frame(), "pod_returns": on["pod_returns"],
                  "weights": on["weights"], "positions": on["positions"]})
    return res


def _md(df):
    rows = [["", *df.columns]] + [[i, *[f"{v:.4f}" if isinstance(v, float) else v
                                         for v in r]] for i, r in zip(df.index, df.values)]
    rows.insert(1, ["---"] * len(rows[0]))
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def _banner(res):
    return "**SYNTHETIC DATA. Illustration only.**\n\n" if res["demo"] else ""


def risk_report(res):
    on = res["on"]
    top = res["exposure"].abs().nlargest(5).index
    return (f"# Daily risk report, {on['returns'].index[-1]:%Y-%m-%d}\n\n{_banner(res)}"
            f"Day return: {on['returns'].iloc[-1]:.2%}. 1-day VaR 99%: {res['var']:.2%}. "
            f"Liquidity-adjusted VaR: {res['lvar']:.2%}. "
            f"Gross offset by netting: {on['netting'].iloc[-1]:.2f}x capital.\n\n"
            f"## Limits\n{_md(res['limits'].set_index('limit'))}\n\n"
            f"## Pods\n{_md(res['pods'])}\n\n## Largest net exposures\n"
            + "\n".join(f"- {t}: {res['exposure'][t]:+.2%}" for t in top))


def investor_letter(res):
    r, rf = res["on"]["returns"], res["on"]["rf"]
    month = r[r.index.to_period("M") == r.index[-1].to_period("M")]
    year = r[r.index.year == r.index[-1].year]
    m = engine.metrics(r, rf)
    lo, hi = res["ci"]
    verdict = ("improved" if lo > 0 else "reduced" if hi < 0
               else "did not measurably change")
    return (f"# Investor letter, {r.index[-1]:%B %Y}\n\n{_banner(res)}Dear investor,\n\n"
            f"These are simulated results, not a live track record. The platform "
            f"returned {(1 + month).prod() - 1:.2%} month to date and "
            f"{(1 + year).prod() - 1:.2%} year to date, net of modeled trading and "
            f"borrow costs but before management or performance fees.\n\n"
            f"Over the full backtest, annual return was {m['CAGR']:.2%}, volatility "
            f"{m['Volatility']:.2%}, Sharpe {m['Sharpe']:.2f} and maximum drawdown "
            f"{m['Max drawdown']:.2%}. In our test, stop rules {verdict} the Sharpe "
            f"ratio (90% interval for the difference: {lo:+.2f} to {hi:+.2f}).\n\n"
            f"Past simulated performance does not predict future results. Models can "
            f"fail when correlations rise or liquidity disappears.\n\nRisk Committee")
