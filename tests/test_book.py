"""Tests for the limit order book matching engine."""

import random

import pytest

from lob import OrderBook


def test_limit_orders_set_best_bid_and_ask():
    book = OrderBook()
    book.add_limit("buy", 99.50, 10)
    book.add_limit("buy", 99.75, 5)
    book.add_limit("sell", 100.25, 8)
    book.add_limit("sell", 100.10, 3)
    assert book.best_bid() == 99.75
    assert book.best_ask() == 100.10
    assert book.mid_price() == pytest.approx(99.925)
    assert book.spread() == pytest.approx(0.35)


def test_crossing_limit_order_matches_at_resting_price():
    book = OrderBook()
    book.add_limit("sell", 100.00, 10)
    incoming = book.add_limit("buy", 100.50, 4)
    assert incoming.remaining == 0
    assert len(book.trades) == 1
    assert book.trades[0].price == 100.00  # prints at the resting price
    assert book.trades[0].qty == 4
    assert book.best_ask() == 100.00
    assert book.total_depth("sell") == 6


def test_market_buy_walks_the_book_in_price_priority():
    book = OrderBook()
    book.add_limit("sell", 100.00, 5)
    book.add_limit("sell", 100.50, 5)
    book.add_limit("sell", 101.00, 5)
    book.add_market("buy", 12)
    # One trade print per resting order consumed: (price, qty).
    assert [(t.price, t.qty) for t in book.trades] == [
        (100.00, 5), (100.50, 5), (101.00, 2)]
    assert book.best_ask() == 101.00
    assert book.total_depth("sell") == 3


def test_time_priority_fifo_at_same_price():
    book = OrderBook()
    first = book.add_limit("sell", 100.00, 5)
    second = book.add_limit("sell", 100.00, 5)
    book.add_market("buy", 7)
    assert len(book.trades) == 2
    assert book.trades[0].maker_order_id == first.order_id
    assert book.trades[0].qty == 5
    assert book.trades[1].maker_order_id == second.order_id
    assert book.trades[1].qty == 2
    assert second.remaining == 3


def test_partial_fill_leaves_remainder_on_book():
    book = OrderBook()
    resting = book.add_limit("sell", 100.00, 10)
    book.add_market("buy", 4)
    assert resting.remaining == 6
    assert book.best_ask() == 100.00
    assert book.total_depth("sell") == 6


def test_cancel_removes_order_and_unknown_cancel_is_false():
    book = OrderBook()
    order = book.add_limit("buy", 99.00, 5)
    assert book.cancel(order.order_id) is True
    assert book.best_bid() is None
    assert book.cancel(order.order_id) is False
    assert book.cancel(99999) is False


def test_market_order_on_empty_book_produces_no_trades():
    book = OrderBook()
    book.add_market("buy", 10)
    assert book.trades == []
    assert book.best_bid() is None


def test_sell_side_matching_is_symmetric():
    book = OrderBook()
    book.add_limit("buy", 99.00, 5)
    book.add_limit("buy", 98.50, 5)
    book.add_market("sell", 7)
    assert [(t.price, t.qty) for t in book.trades] == [(99.00, 5), (98.50, 2)]
    assert book.best_bid() == 98.50


def test_depth_returns_top_levels():
    book = OrderBook()
    for price in (99.00, 99.50, 100.00):
        book.add_limit("buy", price, 2)
    depth = book.depth(levels=2)
    assert depth["bids"] == [(100.00, 2), (99.50, 2)]
    assert depth["asks"] == []


def test_book_never_crossed_under_random_flow():
    rng = random.Random(7)
    book = OrderBook()
    for step in range(2000):
        action = rng.random()
        if action < 0.4:
            side = rng.choice(["buy", "sell"])
            price = round(95 + rng.random() * 10, 2)
            book.add_limit(side, price, rng.randint(1, 10), timestamp=step)
        elif action < 0.7:
            book.add_market(rng.choice(["buy", "sell"]),
                            rng.randint(1, 10), timestamp=step)
        else:
            book.cancel(rng.randint(1, 500))
        assert not book.is_crossed(), f"crossed book at step {step}"
        bid, ask = book.best_bid(), book.best_ask()
        if bid is not None and ask is not None:
            assert bid < ask
    assert len(book.trades) > 0
