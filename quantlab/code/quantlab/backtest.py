"""
backtest.py — turn positions into returns, with costs, and score them.

A position is decided at the close of day t from what is known then. It earns the
return of day t+1. This file is the ONLY place that moves a position forward one
day (`apply_positions`), so there is exactly one spot to check for look-ahead bias:
a strategy that "trades on today's close and also collects today's return" cannot
be written anywhere else.
"""

import numpy as np
import pandas as pd

from .settings import ROLL_WINDOW, TRADING_DAYS


def apply_positions(position: pd.Series, asset_returns: pd.Series,
                    cost_bps: float, train_end) -> pd.DataFrame:
    """What holding `position` would have earned, day by day.

    `position` is decided at the close of each day (1.0 means all-in, 0.5 half).
    It is held the NEXT day: this is the only shift in the project. The first day
    holds nothing because nothing was decided before it.

    Columns: `position` (what was held that day), `turnover` (how much was traded),
    `gross_return`, `cost` (turnover x cost_bps / 10,000), `net_return`,
    `equity_gross`, `equity_net` (growth of 1) and `sample` ("train" up to
    `train_end`, "test" after it).
    """
    held = position.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(0.0)
    gross = held * asset_returns
    cost = turnover * cost_bps / 10_000.0
    net = gross - cost
    sample = np.where(asset_returns.index <= pd.Timestamp(train_end), "train", "test")
    return pd.DataFrame({
        "position": held,
        "turnover": turnover,
        "gross_return": gross,
        "cost": cost,
        "net_return": net,
        "equity_gross": (1.0 + gross).cumprod(),
        "equity_net": (1.0 + net).cumprod(),
        "sample": sample,
    }, index=asset_returns.index)


def max_drawdown(returns: pd.Series) -> float:
    """The worst peak-to-trough fall, as a positive number (0.25 is a 25% fall)."""
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax()
    return float((1.0 - equity / peak).max())


def vol_cv(returns: pd.Series, window: int = ROLL_WINDOW) -> float:
    """How steady the ride was: the spread of rolling volatility, relative to its
    average (the coefficient of variation). Lower is steadier. NaN if the window is
    too short to roll."""
    rolling = returns.rolling(window).std().dropna()
    if len(rolling) < 20 or rolling.mean() == 0:
        return float("nan")
    return float(rolling.std() / rolling.mean())


def metrics(returns: pd.Series, turnover: pd.Series | None = None) -> dict:
    """Score a series of daily returns.

    `sharpe`: average return divided by its volatility, yearly. No risk-free rate is
    subtracted, so read it as a way to compare, not an absolute grade.
    `ann_vol`: volatility, yearly. `max_drawdown`: see max_drawdown.
    `vol_cv`: see vol_cv. `n_trades`: days on which the position was changed.
    `total_return`: growth over the window. `n_days`: days scored.
    """
    spread = float(returns.std())
    sharpe = 0.0
    if spread > 0:
        sharpe = float(returns.mean() / spread * np.sqrt(TRADING_DAYS))
    trades = 0 if turnover is None else int((turnover > 1e-12).sum())
    return {
        "sharpe": sharpe,
        "ann_vol": spread * float(np.sqrt(TRADING_DAYS)),
        "max_drawdown": max_drawdown(returns),
        "vol_cv": vol_cv(returns),
        "total_return": float((1.0 + returns).prod() - 1.0),
        "n_trades": trades,
        "n_days": int(len(returns)),
    }
