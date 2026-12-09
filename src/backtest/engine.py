"""Event-driven backtest of Avellaneda-Stoikov market making.

Each step: the mid-price advances, the market maker cancels its old
quotes and posts fresh Avellaneda-Stoikov quotes into the limit order
book, background liquidity is refreshed, and Poisson market orders
arrive and match against the book. Fills of the market maker's quotes
move cash and inventory; equity is marked to the mid-price every step.

Time is measured in steps and sigma is the per-step price volatility,
so the Avellaneda-Stoikov formulas stay unit-consistent: the engine
converts an annual volatility into a per-step one with
``sigma_step = s0 * annual_vol * sqrt(dt_years)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from data.generator import OrderFlowGenerator, gbm_path, load_prices_yfinance
from lob import OrderBook
from market_maker import AvellanedaStoikov
from .metrics import max_drawdown, max_drawdown_abs, sharpe_ratio, total_return

# One step = one minute: 390 minutes per day, 252 trading days a year.
PERIODS_PER_YEAR = 252 * 390


@dataclass
class BacktestConfig:
    n_steps: int = 2000
    s0: float = 100.0
    mu_annual: float = 0.0
    sigma_annual: float = 0.30
    dt_years: float = 1.0 / PERIODS_PER_YEAR
    gamma: float = 0.001
    kappa: float = 50.0
    arrival_rate: float = 2.0
    max_inventory: int = 20
    quote_size: int = 5
    tick: float = 0.01
    market_order_rate: float = 1.5
    background_depth: int = 4
    # Background orders live this many steps. Default 1: liquidity
    # providers re-price to the current mid every step, so the book
    # never holds stale quotes that the maker could sweep for free.
    background_expiry_steps: int = 1
    seed: int = 42
    # If set, use these prices as the mid-price path instead of GBM.
    mid_prices: np.ndarray | None = None
    adverse_selection_lag: int = 5


@dataclass
class BacktestResult:
    final_pnl: float
    sharpe: float
    sharpe_per_step: float
    max_drawdown: float
    max_drawdown_abs: float
    n_fills: int
    buy_fills: int
    sell_fills: int
    filled_qty: int
    quoted_qty: int
    fill_rate: float
    avg_abs_inventory: float
    max_abs_inventory: int
    final_inventory: int
    turnover: float
    adverse_selection_bps: float
    n_steps: int
    equity: np.ndarray = field(repr=False)
    inventory_path: np.ndarray = field(repr=False)


class MarketMakingBacktest:
    """Runs the event-driven simulation and reports honest metrics."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def _mid_path(self) -> np.ndarray:
        cfg = self.config
        if cfg.mid_prices is not None:
            path = np.asarray(cfg.mid_prices, dtype=float)
            if path.size < cfg.n_steps:
                raise ValueError("mid_prices shorter than n_steps")
            return path[: cfg.n_steps]
        # sigma for the GBM is the per-step *log-return* volatility;
        # the Avellaneda-Stoikov sigma used elsewhere is the per-step
        # *price* volatility (s0 * sigma_log). Do not confuse the two.
        sigma_log = cfg.sigma_annual * np.sqrt(cfg.dt_years)
        mu_step = cfg.mu_annual * cfg.dt_years
        return gbm_path(cfg.n_steps, cfg.s0, mu_step, sigma_log,
                        dt=1.0, seed=cfg.seed)

    def run(self) -> BacktestResult:
        cfg = self.config
        mid = self._mid_path()
        sigma_step = cfg.s0 * cfg.sigma_annual * np.sqrt(cfg.dt_years)

        book = OrderBook()
        maker = AvellanedaStoikov(
            gamma=cfg.gamma, sigma=sigma_step, kappa=cfg.kappa,
            arrival_rate=cfg.arrival_rate, horizon=float(cfg.n_steps),
            max_inventory=cfg.max_inventory, quote_size=cfg.quote_size,
        )
        flow = OrderFlowGenerator(seed=cfg.seed, tick=cfg.tick,
                                  market_order_rate=cfg.market_order_rate,
                                  background_depth=cfg.background_depth)

        cash = 0.0
        inventory = 0
        equity = np.zeros(cfg.n_steps)
        inventory_path = np.zeros(cfg.n_steps, dtype=int)
        fills: list[tuple[int, str, float, int]] = []  # (step, side, price, qty)
        quoted_qty = 0
        turnover = 0.0
        mm_live: dict[int, str] = {}  # order id -> side
        background: list[tuple[int, int]] = []  # (order id, step posted)

        for step in range(cfg.n_steps):
            t = float(step)
            mid_t = float(mid[step])
            n_trades_before = len(book.trades)

            # 1. Cancel the maker's previous quotes and expire stale
            # background orders BEFORE posting anything, so no fresh
            # quote can sweep a stale quote left over from an old mid.
            for order_id in list(mm_live):
                book.cancel(order_id)
            mm_live.clear()
            for order_id, posted in list(background):
                if step - posted >= cfg.background_expiry_steps:
                    book.cancel(order_id)
                    background.remove((order_id, posted))

            # 2. Post fresh Avellaneda-Stoikov quotes. Sizes taper to the
            # remaining headroom so one fill can never breach the limit.
            mm_step_orders: dict[int, str] = {}
            bid, ask = maker.quotes(mid_t, inventory, t)
            bid_size = min(cfg.quote_size, cfg.max_inventory - inventory)
            ask_size = min(cfg.quote_size, cfg.max_inventory + inventory)
            if bid is not None and bid_size > 0:
                price = round(bid / cfg.tick) * cfg.tick
                order = book.add_limit("buy", price, bid_size,
                                       owner="mm", timestamp=step)
                mm_step_orders[order.order_id] = "buy"
                quoted_qty += bid_size
                if order.remaining > 0:
                    mm_live[order.order_id] = "buy"
            if ask is not None and ask_size > 0:
                price = round(ask / cfg.tick) * cfg.tick
                order = book.add_limit("sell", price, ask_size,
                                       owner="mm", timestamp=step)
                mm_step_orders[order.order_id] = "sell"
                quoted_qty += ask_size
                if order.remaining > 0:
                    mm_live[order.order_id] = "sell"

            # 3. Refresh background liquidity around the current mid.
            for side, price, qty in flow.background_limits(mid_t, step):
                order = book.add_limit(side, price, qty,
                                       owner="flow", timestamp=step)
                if order.remaining > 0:
                    background.append((order.order_id, step))

            # 4. Market orders arrive and match against the book.
            for side, qty in flow.market_orders(step):
                book.add_market(side, qty, owner="flow", timestamp=step)

            # 5. Settle the maker's fills from this step's trades. The
            # maker can be the resting (maker) side of a trade or, when
            # a fresh quote crosses the book, the incoming (taker) side.
            for trade in book.trades[n_trades_before:]:
                fill_side = mm_step_orders.get(trade.maker_order_id)
                if fill_side is None:
                    fill_side = mm_step_orders.get(trade.taker_order_id)
                if fill_side is None:
                    continue
                if fill_side == "buy":
                    cash -= trade.price * trade.qty
                    inventory += trade.qty
                    fills.append((step, "buy", trade.price, trade.qty))
                else:
                    cash += trade.price * trade.qty
                    inventory -= trade.qty
                    fills.append((step, "sell", trade.price, trade.qty))
                turnover += trade.price * trade.qty

            equity[step] = cash + inventory * mid_t
            inventory_path[step] = inventory

        returns = np.diff(equity)
        buy_fills = sum(1 for _, side, _, _ in fills if side == "buy")
        sell_fills = sum(1 for _, side, _, _ in fills if side == "sell")
        filled_qty = sum(qty for _, _, _, qty in fills)
        adv_bps = self._adverse_selection(fills, mid)
        per_step_sharpe = (float(returns.mean() / returns.std(ddof=1))
                           if returns.size > 1 and returns.std(ddof=1) > 0
                           else 0.0)

        return BacktestResult(
            final_pnl=float(equity[-1]),
            sharpe=sharpe_ratio(returns, PERIODS_PER_YEAR),
            sharpe_per_step=per_step_sharpe,
            max_drawdown=max_drawdown(equity),
            max_drawdown_abs=max_drawdown_abs(equity),
            n_fills=len(fills),
            buy_fills=buy_fills,
            sell_fills=sell_fills,
            filled_qty=filled_qty,
            quoted_qty=quoted_qty,
            fill_rate=(filled_qty / quoted_qty) if quoted_qty else 0.0,
            avg_abs_inventory=float(np.abs(inventory_path).mean()),
            max_abs_inventory=int(np.abs(inventory_path).max()),
            final_inventory=int(inventory),
            turnover=turnover,
            adverse_selection_bps=adv_bps,
            n_steps=cfg.n_steps,
            equity=equity,
            inventory_path=inventory_path,
        )

    def _adverse_selection(self, fills: list[tuple[int, str, float, int]],
                           mid: np.ndarray) -> float:
        """Mean adverse mid-price move after a fill, in basis points.

        After the maker buys, the mid falling is adverse; after it
        sells, the mid rising is adverse. Positive = the market moved
        against the maker on average after fills.
        """
        cfg = self.config
        lag = cfg.adverse_selection_lag
        moves = []
        for step, side, price, _qty in fills:
            if step + lag >= len(mid):
                continue
            dmid = float(mid[step + lag] - mid[step])
            adverse = -dmid if side == "buy" else dmid
            moves.append(adverse / price * 10_000.0)
        return float(np.mean(moves)) if moves else 0.0


def run_backtest_with_real_prices(symbol: str = "AAPL",
                                  config: BacktestConfig | None = None
                                  ) -> tuple[BacktestResult | None, bool]:
    """Backtest with the mid-price driven by real Yahoo Finance closes.

    Returns (result, used_real_data). If the download fails, returns
    (None, False) and the caller should fall back to synthetic data.
    """
    cfg = config or BacktestConfig()
    closes = load_prices_yfinance(symbol)
    if closes is None or len(closes) < cfg.n_steps:
        return None, False
    # Resample the daily closes onto the step grid by linear interpolation.
    grid = np.linspace(0, len(closes) - 1, cfg.n_steps)
    mid = np.interp(grid, np.arange(len(closes)), closes.to_numpy(dtype=float))
    cfg.mid_prices = mid
    return MarketMakingBacktest(cfg).run(), True
