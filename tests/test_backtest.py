"""Tests for the backtest harness and metrics."""

import numpy as np
import pytest

from backtest import (MarketMakingBacktest, max_drawdown, sharpe_ratio,
                      BacktestConfig)


def test_backtest_is_deterministic_with_fixed_seed():
    cfg = BacktestConfig(n_steps=500, seed=123)
    first = MarketMakingBacktest(cfg).run()
    second = MarketMakingBacktest(cfg).run()
    assert first.final_pnl == pytest.approx(second.final_pnl)
    assert np.array_equal(first.equity, second.equity)
    assert first.n_fills == second.n_fills


def test_backtest_differs_across_seeds():
    a = MarketMakingBacktest(BacktestConfig(n_steps=500, seed=1)).run()
    b = MarketMakingBacktest(BacktestConfig(n_steps=500, seed=2)).run()
    assert a.final_pnl != pytest.approx(b.final_pnl)


def test_inventory_never_exceeds_limit():
    cfg = BacktestConfig(n_steps=1000, seed=42, max_inventory=20)
    result = MarketMakingBacktest(cfg).run()
    assert result.max_abs_inventory <= 20
    assert np.all(np.abs(result.inventory_path) <= 20)


def test_equity_series_length_and_finite():
    cfg = BacktestConfig(n_steps=800, seed=42)
    result = MarketMakingBacktest(cfg).run()
    assert len(result.equity) == 800
    assert np.all(np.isfinite(result.equity))
    assert result.final_pnl == pytest.approx(result.equity[-1])


def test_backtest_produces_fills_and_turnover():
    result = MarketMakingBacktest(BacktestConfig(n_steps=1000, seed=42)).run()
    assert result.n_fills > 0
    assert result.buy_fills > 0
    assert result.sell_fills > 0
    assert result.turnover > 0
    assert 0.0 < result.fill_rate <= 1.0


def test_backtest_runs_on_flat_mid_prices():
    # On a flat mid there is no price risk and no adverse selection:
    # every round trip earns the spread, so PnL is positive and fills
    # are frequent. (With the old 20-step background expiry this was
    # zero fills; with 1-step repricing the maker competes at the touch.)
    flat = np.full(500, 100.0)
    cfg = BacktestConfig(n_steps=500, seed=42, mid_prices=flat)
    result = MarketMakingBacktest(cfg).run()
    assert np.all(np.isfinite(result.equity))
    assert result.n_fills > 0
    assert result.final_pnl > 0


def test_thin_book_and_heavy_flow_produce_fills_on_flat_mid():
    flat = np.full(500, 100.0)
    cfg = BacktestConfig(n_steps=500, seed=42, mid_prices=flat,
                         market_order_rate=6.0, background_depth=1)
    result = MarketMakingBacktest(cfg).run()
    assert result.n_fills > 0
    assert result.turnover > 0


def test_mid_prices_shorter_than_n_steps_raises():
    cfg = BacktestConfig(n_steps=1000, seed=42, mid_prices=np.full(10, 100.0))
    with pytest.raises(ValueError):
        MarketMakingBacktest(cfg).run()


def test_sharpe_is_zero_for_flat_returns():
    assert sharpe_ratio(np.zeros(100), 252 * 390) == 0.0
    assert sharpe_ratio(np.array([0.01]), 252) == 0.0


def test_sharpe_positive_for_consistent_gains():
    returns = np.full(252, 0.001)
    assert sharpe_ratio(returns, 252) == 0.0  # zero vol -> defined as 0.0
    noisy = np.concatenate([np.full(126, 0.002), np.full(126, 0.0)])
    assert sharpe_ratio(noisy, 252) > 0.0


def test_max_drawdown_known_case():
    equity = np.array([100.0, 110.0, 105.0, 90.0, 95.0, 120.0])
    assert max_drawdown(equity) == pytest.approx(20.0 / 110.0)
    assert max_drawdown(np.array([100.0, 101.0, 102.0])) == 0.0
    assert max_drawdown(np.array([])) == 0.0


def test_adverse_selection_is_finite():
    result = MarketMakingBacktest(BacktestConfig(n_steps=1000, seed=42)).run()
    assert np.isfinite(result.adverse_selection_bps)
