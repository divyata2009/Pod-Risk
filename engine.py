"""Pod accounting, shrinkage, allocation, risk rules and backtest."""
import logging

import cvxpy as cp
import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger(__name__)
ANN = 252


# ---------- 1. Standardized pod P&L ----------
def pod_pnl(signals, ret, rf, cfg):
    """Lag signals one day; return held positions and net excess returns."""
    held = {k: s.shift(1).fillna(0) for k, s in signals.items()}
    out = {}
    for k, h in held.items():
        gross = (h * ret.sub(rf, axis=0)).sum(axis=1)
        cost = h.diff().abs().sum(axis=1) * cfg.cost_bps / 1e4
        borrow = h.clip(upper=0).abs().sum(axis=1) * cfg.borrow_bps / 1e4 / ANN
        out[k] = gross - cost - borrow
    return held, pd.DataFrame(out)


# ---------- 2. Shrinkage ----------
def estimate(window, cfg):
    """Shrunk Sharpe (toward zero), shrunk correlation, annual vol and covariance."""
    vol = window.std() * np.sqrt(ANN)
    sr = (window.mean() * ANN / vol.replace(0, np.nan)).fillna(0)
    se2 = (1 + 0.5 * sr**2 / ANN) * ANN / len(window)   # sampling variance
    shrunk = sr * cfg.prior_sd**2 / (cfg.prior_sd**2 + se2)
    corr = window.corr().fillna(0).to_numpy(copy=True)
    corr *= 1 - cfg.corr_shrink
    np.fill_diagonal(corr, 1)
    cov = corr * np.outer(vol, vol)
    return shrunk, pd.DataFrame(corr, vol.index, vol.index), vol, cov


def crowding(book, corr):
    """0 to 1 score: average of positive correlation and holdings overlap."""
    m = book.to_numpy().T                       # pods x tickers
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    unit = np.divide(m, norm, out=np.zeros_like(m), where=norm > 0)
    score = 0.5 * (np.clip(unit @ unit.T, 0, 1) + np.clip(corr.to_numpy(), 0, 1))
    n = len(score)
    return pd.Series((score.sum(1) - np.diag(score)) / max(n - 1, 1), corr.index)


# ---------- 3. Allocation ----------
def allocate(window, book, adv, cfg):
    """Fractional-Kelly optimizer with vol, netted leverage and liquidity limits."""
    sr, corr, vol, cov = estimate(window, cfg)
    crowd = crowding(book, corr)
    mu = ((sr - cfg.crowd_penalty * crowd) * vol).to_numpy()
    E = book.to_numpy()                          # tickers x pods
    limit = cfg.participation * cfg.liquidation_days * adv.fillna(0).to_numpy() / cfg.capital
    w = cp.Variable(len(mu), nonneg=True)
    risk = cp.quad_form(w, cp.psd_wrap(cov))
    cons = [w <= cfg.max_pod, risk <= cfg.target_vol**2,
            cp.norm1(E @ w) <= cfg.max_leverage, cp.abs(E @ w) <= limit]
    prob = cp.Problem(cp.Maximize(mu @ w - risk / (2 * cfg.kelly)), cons)
    try:
        prob.solve()
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise cp.SolverError(prob.status)
        sol = np.clip(w.value, 0, None)
    except cp.SolverError as exc:
        log.warning("Optimizer failed, going flat: %s", exc)
        sol = np.zeros(len(mu))
    return pd.Series(sol, window.columns)


def risk_contribution(w, cov):
    """Component contributions to annual volatility; they sum to total vol."""
    sigma = float(np.sqrt(max(w @ cov @ w, 0)))
    return (w * (cov @ w) / sigma if sigma > 1e-12 else 0 * w), sigma


# ---------- 4. Stop and recovery rules ----------
SCALE = {"active": 1.0, "reduced": 0.5, "stopped": 0.0, "probation": 0.5}


def stop_rules(pnl, cfg):
    """State machine on each pod's paper NAV. Output at t applies from t+1."""
    scales, states = {}, {}
    for pod in pnl:
        r = pnl[pod].to_numpy()
        nav = peak = 1.0
        state, age = "active", 0
        sc, st = [], []
        for t, x in enumerate(r):
            nav *= 1 + x
            peak = max(peak, nav)
            dd, age = nav / peak - 1, age + 1
            new = state
            if state in ("active", "reduced"):
                if dd <= -cfg.hard_dd:
                    new = "stopped"
                elif dd <= -cfg.soft_dd:
                    new = "reduced"
                elif dd > -cfg.soft_dd / 2:
                    new = "active"
            elif state == "stopped":
                # Re-entry needs time served AND positive recent paper P&L.
                if age >= cfg.cooloff and r[max(t - 20, 0):t + 1].sum() > 0:
                    new, peak = "probation", nav
            elif dd <= -cfg.soft_dd:
                new = "stopped"
            elif age >= cfg.probation:
                new = "active"
            if new != state:
                state, age = new, 0
            sc.append(SCALE[state])
            st.append(state)
        scales[pod], states[pod] = sc, st
    return (pd.DataFrame(scales, pnl.index).shift(1).fillna(1),
            pd.DataFrame(states, pnl.index))


# ---------- Backtest with netting ----------
def backtest(signals, px, adv, rf, cfg, use_stops=True):
    ret = px.pct_change().fillna(0)
    held, pnl = pod_pnl(signals, ret, rf, cfg)
    scales, states = stop_rules(pnl, cfg)
    if not use_stops:
        scales = scales * 0 + 1
    pods, T = list(pnl), len(px)
    if T <= cfg.lookback + 2:
        raise ValueError("History is shorter than the lookback window")
    cube = np.stack([held[p].to_numpy() for p in pods], axis=2)  # T x N x pods
    r, f, liq = ret.to_numpy(), rf.to_numpy(), adv.fillna(0).to_numpy()

    W = np.zeros((T, len(pods)))
    net = np.zeros((T, px.shape[1]))
    firm = np.zeros(T)
    netting = np.zeros(T)
    nav = peak = 1.0
    throttle, target = 1.0, np.zeros(len(pods))
    for t in range(cfg.lookback, T):
        if (t - cfg.lookback) % cfg.rebalance == 0:
            # Data through t-1 only; cube[t] is already a lagged holding.
            book = pd.DataFrame(cube[t], px.columns, pods)
            target = allocate(pnl.iloc[t - cfg.lookback:t], book,
                              adv.iloc[t], cfg).to_numpy()
        W[t] = target * scales.iloc[t].to_numpy() * throttle
        h = cube[t] @ W[t]
        # Hard limits are re-applied daily because pod books move between rebalances.
        limit = cfg.participation * cfg.liquidation_days * liq[t] / cfg.capital
        h = np.clip(h, -limit, limit)
        gross = np.abs(h).sum()
        if gross > cfg.max_leverage:
            h *= cfg.max_leverage / gross
        net[t] = h
        netting[t] = np.abs(cube[t] * W[t]).sum() - np.abs(cube[t] @ W[t]).sum()
        cost = np.abs(h - net[t - 1]).sum() * cfg.cost_bps / 1e4
        borrow = -h[h < 0].sum() * cfg.borrow_bps / 1e4 / ANN
        firm[t] = f[t] + h @ (r[t] - f[t]) - cost - borrow
        nav *= 1 + firm[t]
        peak = max(peak, nav)
        if use_stops:  # decided today, effective tomorrow
            dd = nav / peak - 1
            if dd <= -cfg.firm_dd:
                throttle = 0.5
            elif dd > -cfg.firm_dd / 2:
                throttle = 1.0
    live = slice(cfg.lookback, None)
    idx = px.index[live]
    return {
        "returns": pd.Series(firm[live], idx, name="firm"),
        "rf": rf.iloc[live], "pod_returns": pnl.iloc[live],
        "weights": pd.DataFrame(W[live], idx, pods),
        "positions": pd.DataFrame(net[live], idx, px.columns),
        "netting": pd.Series(netting[live], idx),
        "states": states.iloc[live], "book": pd.DataFrame(cube[-1], px.columns, pods),
    }


# ---------- Metrics and rule testing ----------
def drawdown(r):
    nav = (1 + r).cumprod()
    return nav / nav.cummax().clip(lower=1) - 1


def metrics(r, rf):
    ex = r - rf
    cagr = (1 + r).prod() ** (ANN / len(r)) - 1
    vol = r.std() * np.sqrt(ANN)
    down = np.sqrt((ex.clip(upper=0) ** 2).mean() * ANN)
    mdd = drawdown(r).min()
    var = -r.quantile(0.01)
    return {"CAGR": cagr, "Volatility": vol,
            "Sharpe": ex.mean() / ex.std() * np.sqrt(ANN) if ex.std() > 0 else 0,
            "Sortino": ex.mean() * ANN / down if down > 0 else 0,
            "Max drawdown": mdd, "Calmar": cagr / -mdd if mdd < 0 else 0,
            "VaR 99% (1d)": var,
            "ES 99% (1d)": -r[r <= -var].mean()}


def bootstrap_diff(a, b, rf, n=1000, block=21):
    """90% interval for Sharpe(a) - Sharpe(b), paired circular block bootstrap."""
    x = np.column_stack([a - rf, b - rf])
    rng = np.random.default_rng(1)
    T = len(x)
    starts = rng.integers(0, T, (n, T // block + 1))
    idx = ((starts[..., None] + np.arange(block)) % T).reshape(n, -1)[:, :T]
    s = x[idx]
    sr = s.mean(1) / (s.std(1) + 1e-12) * np.sqrt(ANN)
    return np.percentile(sr[:, 0] - sr[:, 1], [5, 95])