import numpy as np
import pandas as pd
import pytest

from pods.config import Config
from pods.engine import backtest


@pytest.mark.parametrize("change", ["rewrite", "truncate"])
def test_backtest_ignores_future_data(change):
    dates = pd.bdate_range("2024-01-02", periods=75)
    steps = np.arange(len(dates))
    prices = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1.002 + 0.002 * (steps % 2)),
            "B": 100 * np.cumprod(1.001 + 0.001 * (steps % 3)),
        },
        index=dates,
    )
    adv = pd.DataFrame(500e6, index=dates, columns=prices.columns)
    rf = pd.Series(0.0, index=dates)
    signals = {
        "Pod A": pd.DataFrame({"A": 1.0, "B": 0.0}, index=dates),
        "Pod B": pd.DataFrame({"A": 0.0, "B": 1.0}, index=dates),
    }
    cfg = Config(lookback=60, rebalance=5)
    cutoff = dates[65]

    baseline = backtest(signals, prices, adv, rf, cfg)
    assert baseline["positions"].loc[cutoff].abs().sum() > 0

    if change == "rewrite":
        future = dates > cutoff
        prices.loc[future, "A"] *= 0.5
        signals["Pod B"].loc[future, "B"] = -1.0
    else:
        prices = prices.loc[:cutoff]
        adv = adv.loc[:cutoff]
        rf = rf.loc[:cutoff]
        signals = {pod: frame.loc[:cutoff] for pod, frame in signals.items()}

    rerun = backtest(signals, prices, adv, rf, cfg)
    for key in ("weights", "positions", "states"):
        pd.testing.assert_frame_equal(
            baseline[key].loc[:cutoff],
            rerun[key].loc[:cutoff],
            check_exact=True,
        )
    pd.testing.assert_series_equal(
        baseline["returns"].loc[:cutoff],
        rerun["returns"].loc[:cutoff],
        check_exact=True,
    )