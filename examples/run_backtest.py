"""Run a short Avellaneda-Stoikov market-making backtest end to end.

Usage:
    python examples/run_backtest.py [--steps N] [--seed S] [--symbol TICKER]

With --symbol, the mid-price is driven by real Yahoo Finance closes for
that ticker; if the download fails the run falls back to synthetic GBM
prices and says so.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backtest import (BacktestConfig, MarketMakingBacktest,
                      run_backtest_with_real_prices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symbol", type=str, default=None,
                        help="e.g. AAPL — drive the mid-price from real closes")
    args = parser.parse_args()

    cfg = BacktestConfig(n_steps=args.steps, seed=args.seed)
    used_real = False
    if args.symbol:
        result, used_real = run_backtest_with_real_prices(args.symbol, cfg)
        if result is None:
            print(f"Could not load {args.symbol} from Yahoo Finance — "
                  "falling back to synthetic GBM prices.")
            result = MarketMakingBacktest(cfg).run()
    else:
        result = MarketMakingBacktest(cfg).run()

    print(f"Avellaneda-Stoikov market-making backtest "
          f"({args.steps} steps, seed {args.seed}, "
          f"{'real ' + args.symbol + ' prices' if used_real else 'synthetic GBM'})")
    print(f"  Final PnL:            ${result.final_pnl:10.2f}")
    print(f"  PnL / turnover:       {result.final_pnl / result.turnover * 10_000:10.2f} bps")
    print(f"  Sharpe (annualised):  {result.sharpe:10.2f}")
    print(f"  Sharpe (per step):    {result.sharpe_per_step:10.4f}")
    print(f"  Max drawdown:         ${result.max_drawdown_abs:10.2f} "
          f"({result.max_drawdown * 100:.1f}% of peak equity)")
    print(f"  Fills:                {result.n_fills} "
          f"({result.buy_fills} buys / {result.sell_fills} sells)")
    print(f"  Fill rate:            {result.fill_rate * 100:9.1f}%")
    print(f"  Turnover:             ${result.turnover:10,.2f}")
    print(f"  Avg |inventory|:      {result.avg_abs_inventory:10.2f} "
          f"(max {result.max_abs_inventory}, final {result.final_inventory})")
    print(f"  Adverse selection:    {result.adverse_selection_bps:10.2f} bps "
          f"per fill (positive = market moved against the maker)")


if __name__ == "__main__":
    main()
