import numpy as np
import pandas as pd
import pytest

from pods.config import Config
from pods.engine import risk_contribution, stop_rules


def test_contributions_sum_to_vol():
    cov = np.array([[.04, .01], [.01, .09]])
    comp, sigma = risk_contribution(np.array([.5, .3]), cov)
    assert comp.sum() == pytest.approx(sigma)


def test_stop_is_lagged_one_day():
    pnl = pd.DataFrame({"a": [0, -.2, 0]})
    scale, _ = stop_rules(pnl, Config())
    assert scale.a.tolist() == [1, 1, 0]


def test_bad_limits_rejected():
    with pytest.raises(ValueError):
        Config(soft_dd=.2, hard_dd=.1)
