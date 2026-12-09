"""Tests for the Avellaneda-Stoikov market maker."""

import math

import pytest

from market_maker import AvellanedaStoikov


def make_mm(**overrides):
    params = dict(gamma=0.001, sigma=0.10, kappa=50.0, arrival_rate=2.0,
                  horizon=2000.0, max_inventory=20, quote_size=5)
    params.update(overrides)
    return AvellanedaStoikov(**params)


def test_reservation_price_falls_with_long_inventory():
    mm = make_mm()
    assert mm.reservation_price(100.0, 10, 0.0) < 100.0
    assert (mm.reservation_price(100.0, 20, 0.0)
            < mm.reservation_price(100.0, 10, 0.0))


def test_reservation_price_rises_with_short_inventory():
    mm = make_mm()
    assert mm.reservation_price(100.0, -10, 0.0) > 100.0


def test_reservation_price_equals_mid_at_zero_inventory():
    mm = make_mm()
    assert mm.reservation_price(100.0, 0, 0.0) == pytest.approx(100.0)


def test_spread_increases_with_gamma():
    low = make_mm(gamma=0.001).optimal_spread(0.0)
    high = make_mm(gamma=0.01).optimal_spread(0.0)
    assert high > low


def test_spread_increases_with_sigma():
    low = make_mm(sigma=0.05).optimal_spread(0.0)
    high = make_mm(sigma=0.20).optimal_spread(0.0)
    assert high > low


def test_spread_shrinks_as_horizon_ends():
    mm = make_mm()
    assert mm.optimal_spread(1999.0) < mm.optimal_spread(0.0)
    assert mm.optimal_spread(2000.0) == pytest.approx(
        (2.0 / mm.gamma) * math.log(1.0 + mm.gamma / mm.kappa))


def test_quotes_symmetric_around_reservation_price():
    mm = make_mm()
    bid, ask = mm.quotes(100.0, 5, 0.0)
    r = mm.reservation_price(100.0, 5, 0.0)
    assert bid < r < ask
    assert (r - bid) == pytest.approx(ask - r)
    assert (ask - bid) == pytest.approx(mm.optimal_spread(0.0))


def test_bid_always_below_ask():
    mm = make_mm()
    for inventory in (-20, -5, 0, 5, 20):
        bid, ask = mm.quotes(100.0, inventory, 100.0)
        if bid is not None and ask is not None:
            assert bid < ask


def test_inventory_limit_blocks_buying_when_max_long():
    mm = make_mm()
    bid, ask = mm.quotes(100.0, 20, 0.0)
    assert bid is None
    assert ask is not None


def test_inventory_limit_blocks_selling_when_max_short():
    mm = make_mm()
    bid, ask = mm.quotes(100.0, -20, 0.0)
    assert ask is None
    assert bid is not None


def test_quote_sizes_taper_to_zero_at_limit():
    mm = make_mm()
    assert mm.quote_sizes(20) == (0, 5)
    assert mm.quote_sizes(-20) == (5, 0)
    assert mm.quote_sizes(0) == (5, 5)


def test_arrival_intensity_decreases_with_distance():
    mm = make_mm()
    assert mm.arrival_intensity(0.0) == pytest.approx(2.0)
    assert mm.arrival_intensity(0.10) < mm.arrival_intensity(0.01)
    assert mm.arrival_intensity(1.0) > 0.0


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        make_mm(gamma=0.0)
    with pytest.raises(ValueError):
        make_mm(sigma=-1.0)
    with pytest.raises(ValueError):
        make_mm(kappa=0.0)
    with pytest.raises(ValueError):
        make_mm(max_inventory=0)
