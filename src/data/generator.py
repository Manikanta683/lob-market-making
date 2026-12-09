"""Order-flow and price simulation, plus a real-price loader.

Synthetic flow is the default: a geometric Brownian motion mid-price and
Poisson order arrivals around it. Real prices can be loaded from Yahoo
Finance to drive the mid-price instead; if the network or the ticker is
unavailable the loader returns None and callers fall back to synthetic
data (see the backtest engine).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def gbm_path(n_steps: int, s0: float, mu: float, sigma: float,
             dt: float, seed: int | None = None) -> np.ndarray:
    """Simulate a geometric Brownian motion mid-price path.

    n_steps points, starting at s0, with drift mu and volatility sigma
    (both per unit time) and time step dt. Prices stay positive.
    """
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n_steps)
    log_returns = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * shocks
    path = s0 * np.exp(np.cumsum(log_returns))
    path[0] = s0
    return path


def load_prices_yfinance(symbol: str, period: str = "6mo",
                         interval: str = "1d") -> pd.Series | None:
    """Load daily closes from Yahoo Finance. Returns None on any failure
    (no network, bad ticker, empty data) so callers can fall back."""
    try:
        import yfinance as yf
        data = yf.download(symbol, period=period, interval=interval,
                           progress=False, auto_adjust=True)
        if data is None or data.empty:
            return None
        closes = data["Close"]
        if isinstance(closes, pd.DataFrame):
            closes = closes.iloc[:, 0]
        closes = closes.dropna()
        return closes if not closes.empty else None
    except Exception:
        return None


class OrderFlowGenerator:
    """Synthetic order flow around a mid-price path.

    Each step produces: background limit orders on both sides (so the
    market maker's quotes are not the only liquidity), market orders
    arriving as a Poisson process, and random cancels of background
    orders. All randomness comes from one seeded generator, so a run is
    fully reproducible.
    """

    def __init__(self, seed: int | None = None, tick: float = 0.01,
                 market_order_rate: float = 1.5,
                 background_depth: int = 4) -> None:
        self.rng = np.random.default_rng(seed)
        self.tick = tick
        self.market_order_rate = market_order_rate
        self.background_depth = background_depth

    def background_limits(self, mid: float, timestamp: int
                          ) -> list[tuple[str, float, int]]:
        """Limit orders stacked a few ticks away from the mid on each side."""
        orders = []
        for side in ("buy", "sell"):
            for level in range(1, self.background_depth + 1):
                offset = level * self.tick * float(
                    self.rng.integers(1, 4))
                price = round(mid - offset, 2) if side == "buy" \
                    else round(mid + offset, 2)
                qty = int(self.rng.integers(1, 11))
                orders.append((side, price, qty))
        return orders

    def market_orders(self, timestamp: int) -> list[tuple[str, int]]:
        """Poisson market-order arrivals for one step: (side, qty)."""
        n = int(self.rng.poisson(self.market_order_rate))
        orders = []
        for _ in range(n):
            side = "buy" if self.rng.random() < 0.5 else "sell"
            qty = int(self.rng.integers(1, 6))
            orders.append((side, qty))
        return orders

    def mid_shock(self, sigma_step: float) -> float:
        """One Gaussian mid-price shock (per-step volatility)."""
        return float(self.rng.normal(0.0, sigma_step))
