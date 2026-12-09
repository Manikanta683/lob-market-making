"""Avellaneda-Stoikov (2008) market making.

The market maker posts a bid and an ask around a *reservation price* that
is shifted away from the mid-price by the current inventory, and earns the
spread. Closed-form quotes (Avellaneda & Stoikov, "High-frequency trading
in a limit order book", Quantitative Finance 2008):

    reservation price  r = s - q * gamma * sigma^2 * (T - t)
    optimal spread     d = gamma * sigma^2 * (T - t)
                           + (2 / gamma) * ln(1 + gamma / kappa)

where s is the mid-price, q the inventory, gamma the risk aversion,
sigma the mid-price volatility, T - t the remaining horizon, kappa the
exponential decay of the order-arrival intensity, and A its base level.
The spread is split evenly around the reservation price, so the bid is
r - d/2 and the ask is r + d/2.

Fill intensity at a distance delta from the mid-price follows
lambda(delta) = A * exp(-kappa * delta): quotes further from the mid
are hit less often, which is the model's central trade-off.
"""

from __future__ import annotations

import math


class AvellanedaStoikov:
    """Avellaneda-Stoikov quoting engine with inventory limits."""

    def __init__(self, gamma: float, sigma: float, kappa: float,
                 arrival_rate: float, horizon: float,
                 max_inventory: int, quote_size: int = 1) -> None:
        if gamma <= 0:
            raise ValueError("gamma (risk aversion) must be positive")
        if sigma <= 0:
            raise ValueError("sigma (volatility) must be positive")
        if kappa <= 0:
            raise ValueError("kappa (intensity decay) must be positive")
        if arrival_rate <= 0:
            raise ValueError("arrival_rate must be positive")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if max_inventory <= 0:
            raise ValueError("max_inventory must be positive")
        if quote_size <= 0:
            raise ValueError("quote_size must be positive")
        self.gamma = gamma
        self.sigma = sigma
        self.kappa = kappa
        self.arrival_rate = arrival_rate
        self.horizon = horizon
        self.max_inventory = max_inventory
        self.quote_size = quote_size

    def time_left(self, t: float) -> float:
        """Remaining horizon, floored at zero."""
        return max(self.horizon - t, 0.0)

    def reservation_price(self, mid: float, inventory: int, t: float) -> float:
        """Inventory-skewed reference price.

        Long inventory (q > 0) pushes the reservation price below the mid,
        so the maker quotes lower and sells more aggressively; short
        inventory does the opposite.
        """
        return mid - inventory * self.gamma * self.sigma ** 2 * self.time_left(t)

    def optimal_spread(self, t: float) -> float:
        """Total bid-ask spread the model prescribes at time t."""
        tau = self.time_left(t)
        return (self.gamma * self.sigma ** 2 * tau
                + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa))

    def arrival_intensity(self, delta: float) -> float:
        """Expected fill intensity at distance `delta` from the mid-price."""
        return self.arrival_rate * math.exp(-self.kappa * delta)

    def quotes(self, mid: float, inventory: int, t: float
               ) -> tuple[float | None, float | None]:
        """Return (bid, ask) quotes, or None for a side blocked by the
        inventory limit. When long at the limit the maker stops buying;
        when short at the limit it stops selling.
        """
        if inventory >= self.max_inventory and inventory <= -self.max_inventory:
            return None, None
        r = self.reservation_price(mid, inventory, t)
        half = self.optimal_spread(t) / 2.0
        bid = r - half if inventory < self.max_inventory else None
        ask = r + half if inventory > -self.max_inventory else None
        return bid, ask

    def quote_sizes(self, inventory: int) -> tuple[int, int]:
        """(bid_size, ask_size). Size tapers to zero at the limit so the
        maker never breaches it with a single fill."""
        bid_size = self.quote_size if inventory < self.max_inventory else 0
        ask_size = self.quote_size if inventory > -self.max_inventory else 0
        return bid_size, ask_size
