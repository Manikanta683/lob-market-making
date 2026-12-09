"""Event-driven market-making backtests and metrics."""

from .engine import (BacktestConfig, BacktestResult, MarketMakingBacktest,
                     run_backtest_with_real_prices)
from .metrics import (max_drawdown, max_drawdown_abs, sharpe_ratio,
                      total_return)

__all__ = [
    "BacktestConfig", "BacktestResult", "MarketMakingBacktest",
    "run_backtest_with_real_prices", "max_drawdown", "max_drawdown_abs",
    "sharpe_ratio", "total_return",
]
