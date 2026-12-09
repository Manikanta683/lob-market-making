"""Limit order book matching engine.

Price-time priority: orders at a better price execute first; orders at the
same price execute in arrival (FIFO) order. Trades print at the resting
(maker) order's price. The book can never be crossed: any incoming order
that would cross the spread is matched immediately against the book.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Order:
    """A single order resting in, or submitted to, the book."""

    order_id: int
    side: str  # "buy" or "sell"
    price: float | None  # None means market order
    qty: int
    timestamp: int = 0
    owner: str = ""  # free-form tag, e.g. "mm" for the market maker
    remaining: int = field(init=False)

    def __post_init__(self) -> None:
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side!r}")
        if self.qty <= 0:
            raise ValueError("qty must be positive")
        if self.price is not None and self.price <= 0:
            raise ValueError("price must be positive")
        self.remaining = self.qty

    @property
    def is_market(self) -> bool:
        return self.price is None


@dataclass
class Trade:
    """One executed trade print."""

    trade_id: int
    price: float
    qty: int
    aggressor_side: str  # side of the incoming (taker) order
    maker_order_id: int
    taker_order_id: int
    timestamp: int


class OrderBook:
    """A limit order book with price-time priority matching."""

    def __init__(self) -> None:
        self.bids: dict[float, deque[Order]] = {}
        self.asks: dict[float, deque[Order]] = {}
        self.trades: list[Trade] = []
        self._next_order_id = 1
        self._next_trade_id = 1
        self._orders: dict[int, Order] = {}  # resting orders by id

    # -- submission -----------------------------------------------------
    def add_limit(self, side: str, price: float, qty: int,
                  owner: str = "", timestamp: int = 0) -> Order:
        order = Order(order_id=self._next_order_id, side=side, price=price,
                      qty=qty, timestamp=timestamp, owner=owner)
        self._next_order_id += 1
        self._match(order)
        if order.remaining > 0:
            self._rest(order)
        return order

    def add_market(self, side: str, qty: int,
                   owner: str = "", timestamp: int = 0) -> Order:
        order = Order(order_id=self._next_order_id, side=side, price=None,
                      qty=qty, timestamp=timestamp, owner=owner)
        self._next_order_id += 1
        self._match(order)
        return order

    def cancel(self, order_id: int) -> bool:
        """Remove a resting order. Returns True if it was on the book."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        queue = self._side_book(order.side)[order.price]
        queue.remove(order)
        if not queue:
            del self._side_book(order.side)[order.price]
        return True

    # -- matching -------------------------------------------------------
    def _match(self, incoming: Order) -> None:
        opposite = self.asks if incoming.side == "buy" else self.bids
        while incoming.remaining > 0 and opposite:
            best_price = min(opposite) if incoming.side == "buy" else max(opposite)
            if not incoming.is_market:
                if incoming.side == "buy" and incoming.price < best_price:
                    break
                if incoming.side == "sell" and incoming.price > best_price:
                    break
            queue = opposite[best_price]
            resting = queue[0]
            fill = min(incoming.remaining, resting.remaining)
            incoming.remaining -= fill
            resting.remaining -= fill
            self.trades.append(Trade(
                trade_id=self._next_trade_id,
                price=resting.price,
                qty=fill,
                aggressor_side=incoming.side,
                maker_order_id=resting.order_id,
                taker_order_id=incoming.order_id,
                timestamp=incoming.timestamp,
            ))
            self._next_trade_id += 1
            if resting.remaining == 0:
                queue.popleft()
                del self._orders[resting.order_id]
            if not queue:
                del opposite[best_price]

    def _rest(self, order: Order) -> None:
        book = self._side_book(order.side)
        book.setdefault(order.price, deque()).append(order)
        self._orders[order.order_id] = order

    def _side_book(self, side: str) -> dict[float, deque[Order]]:
        return self.bids if side == "buy" else self.asks

    # -- queries --------------------------------------------------------
    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

    def mid_price(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2.0

    def spread(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    def depth(self, levels: int = 5) -> dict[str, list[tuple[float, int]]]:
        """Top `levels` of each side as [(price, total qty), ...]."""
        bids = sorted(self.bids.items(), reverse=True)[:levels]
        asks = sorted(self.asks.items())[:levels]
        return {
            "bids": [(p, sum(o.remaining for o in q)) for p, q in bids],
            "asks": [(p, sum(o.remaining for o in q)) for p, q in asks],
        }

    def total_depth(self, side: str) -> int:
        return sum(o.remaining for q in self._side_book(side).values() for o in q)

    def is_crossed(self) -> bool:
        """True if best bid >= best ask (must never happen after matching)."""
        bid, ask = self.best_bid(), self.best_ask()
        return bid is not None and ask is not None and bid >= ask

    def snapshot(self) -> dict:
        return {
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "mid": self.mid_price(),
            "spread": self.spread(),
            "bid_depth": self.total_depth("buy"),
            "ask_depth": self.total_depth("sell"),
            "n_trades": len(self.trades),
        }
