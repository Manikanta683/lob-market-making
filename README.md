# lob-market-making

A limit order book simulator with an Avellaneda–Stoikov market-making
strategy, built as a single clean Python package.

- A real matching engine: limit / market / cancel orders, price–time
  priority, trade prints, best bid/ask, spread and depth. The book can
  never be crossed — every crossing order is matched on arrival.
- Avellaneda–Stoikov (2008) quoting: reservation price skewed by
  inventory, optimal spread from risk aversion (γ), volatility (σ) and
  order-arrival intensity (κ, A), with hard position limits and quote
  sizes that taper to the remaining headroom.
- An event-driven backtest: the maker cancels and re-posts quotes every
  step, background liquidity re-prices to the current mid every step,
  and Poisson market orders match against the book. Reports PnL, Sharpe,
  drawdown, fill rate, inventory path, turnover and adverse selection.
- Synthetic order flow (GBM mid-price, Poisson arrivals) plus a Yahoo
  Finance loader that can drive the mid-price from real closes.

## Structure

```
src/
  lob/            Order, Trade, OrderBook (matching engine)
  market_maker/   AvellanedaStoikov quoting engine
  data/           GBM paths, Poisson order-flow generator, yfinance loader
  backtest/       event-driven engine + performance metrics
tests/            pytest suite (42 tests)
examples/         run_backtest.py — runnable end-to-end demo
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python examples/run_backtest.py                 # synthetic GBM, 2000 steps
python examples/run_backtest.py --steps 5000 --seed 7
python examples/run_backtest.py --symbol AAPL   # real closes, if reachable
python -m pytest -q
```

## The model

Reservation price and optimal spread (Avellaneda & Stoikov 2008):

```
r = s - q * γ * σ² * (T - t)
δ = γ * σ² * (T - t) + (2 / γ) * ln(1 + γ / κ)
bid = r - δ/2,  ask = r + δ/2
```

Time is measured in steps and σ is the per-step price volatility, so the
formulas stay unit-consistent. Fill intensity at distance δ from the mid
follows λ(δ) = A·exp(−κδ). Default parameters: γ = 0.001, κ = 50 /$,
A = 2.0 per step, σ from 30% annual volatility on a $100 stock,
quote size 5, max inventory ±20, tick $0.01, one step = one minute.

## Results — measured, not promised

Backtest: 2,000 steps (~5 trading days), $100 stock, 30% annual vol,
seed 42 / 7 / 123. Run with `python examples/run_backtest.py`.

| Seed | Final PnL | PnL / turnover | Sharpe (per step) | Max drawdown | Fills | Fill rate | Turnover | Avg \|inventory\| | Adverse selection |
|------|-----------|----------------|-------------------|--------------|-------|-----------|----------|------------------|-------------------|
| 42   | +$16.35   | 0.36 bps       | 0.0275            | $13.75       | 1,732 | 23.7%     | $458,325 | 2.34             | −0.09 bps         |
| 7    | +$17.00   | 0.37 bps       | 0.0268            | $14.95       | 1,760 | 24.8%     | $464,560 | 2.47             | +0.15 bps         |
| 123  | +$5.62    | 0.12 bps       | 0.0083            | $14.21       | 1,674 | 23.4%     | $475,518 | 2.39             | +0.11 bps         |

Read this plainly:

- **The strategy barely breaks even.** It earns 0.12–0.37 basis points of
  turnover — $5.62 to $17.00 over five simulated days on ~$460k of
  trading. Any realistic fee, exchange cost or infrastructure cost wipes
  it out. There are no fees in this simulation.
- **The annualised Sharpe (2.6–8.6) is inflated.** It comes from
  annualising one-minute returns; the honest number is the per-step
  Sharpe of 0.008–0.028 — a tiny edge per step, not a money machine.
- **Max drawdown is reported in dollars, not percent.** Equity starts at
  $0, so a percentage drawdown is meaningless (it prints as >1000%).
  The dollar drawdown, $13.75–$14.95, is the real number.
- **Adverse selection is ~0 by construction.** The mid-price is a pure
  GBM random walk with no informed flow, so fills carry no information.
  In a real market, informed flow would move the mid against the maker
  after fills and this number would be positive and material.
- **Inventory control works.** Average |inventory| stays ~2.4 against a
  ±20 limit, and the limit is never breached — quote sizes taper to the
  remaining headroom.
- **Yahoo Finance was unreachable from the machine this was built on**
  (verified 9 Dec 2026), so the real-price mode falls back to synthetic
  GBM and says so. The loader itself is tested; the network is the
  limitation, not the code.

An earlier version of this backtest let background orders sit stale for
20 steps while the mid moved ~10 ticks a step; the maker's fresh quotes
swept those stale quotes and the PnL looked 25x better. That was a
simulation artifact, not edge. Background liquidity now re-prices every
step, and the numbers above are what remains.

## Tests

42 tests, all passing:

```bash
python -m pytest -q   # 42 passed
```

Coverage: price–time priority, partial fills, cancels, the no-crossed-book
invariant under 2,000 random operations, Avellaneda–Stoikov quote math
(reservation-price skew, spread vs γ/σ/horizon, inventory limits),
backtest determinism (same seed → identical PnL), inventory-limit
compliance, and metric edge cases.

## Author

Manikanta Chowdavaram — B.Tech AI & ML, Parul University.
