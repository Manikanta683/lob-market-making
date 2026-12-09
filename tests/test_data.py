"""Tests for the data generators and price loader."""

import numpy as np
import pytest

from data import OrderFlowGenerator, gbm_path, load_prices_yfinance


def test_gbm_is_deterministic_with_fixed_seed():
    a = gbm_path(100, 100.0, 0.0, 0.01, 1.0, seed=5)
    b = gbm_path(100, 100.0, 0.0, 0.01, 1.0, seed=5)
    assert np.array_equal(a, b)


def test_gbm_prices_stay_positive_and_have_right_length():
    path = gbm_path(500, 100.0, 0.0, 0.02, 1.0, seed=5)
    assert len(path) == 500
    assert np.all(path > 0)
    assert path[0] == 100.0


def test_gbm_differs_across_seeds():
    a = gbm_path(100, 100.0, 0.0, 0.01, 1.0, seed=1)
    b = gbm_path(100, 100.0, 0.0, 0.01, 1.0, seed=2)
    assert not np.array_equal(a, b)


def test_flow_market_orders_have_positive_qty():
    flow = OrderFlowGenerator(seed=3)
    for _ in range(50):
        for side, qty in flow.market_orders(0):
            assert side in ("buy", "sell")
            assert qty > 0


def test_flow_background_limits_straddle_the_mid():
    flow = OrderFlowGenerator(seed=3, tick=0.01)
    orders = flow.background_limits(100.0, 0)
    buys = [p for s, p, _ in orders if s == "buy"]
    sells = [p for s, p, _ in orders if s == "sell"]
    assert buys and sells
    assert max(buys) < 100.0 < min(sells)
    assert all(qty > 0 for _, _, qty in orders)


def test_yfinance_loader_returns_none_on_failure(monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("no network")))
    assert load_prices_yfinance("FAKE") is None


def test_yfinance_loader_returns_none_on_empty_data(monkeypatch):
    import pandas as pd
    import yfinance as yf
    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())
    assert load_prices_yfinance("FAKE") is None
