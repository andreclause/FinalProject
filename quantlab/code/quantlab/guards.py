"""
guards.py — the checks that keep the result honest.

Three kinds:
  * truncation_test: proves a signal at date D does not change when the data after D
    is deleted (so it cannot be using the future).
  * result_warnings: plain-language warnings attached to a result.
  * register_trial: counts how many ticker/setting combinations were tried in a
    session (the more you try, the likelier one looks good by luck).
"""

import numpy as np
import pandas as pd

from . import fmt
from .data import slice_asof
from .settings import (
    HIGH_SHARPE,
    MIN_ALPHA,
    MIN_HISTORY_DAYS,
    MIN_TEST_DAYS,
    MIN_TRADES,
    POOR_FIT_PERSISTENCE,
)


def truncation_test(signal_fn, returns: pd.Series, cut_date, tolerance: float = 1e-9):
    """Does cutting off the future change the signal's past?

    `signal_fn(returns)` must return a Series indexed like `returns`. It is run on
    all the data and on the data up to `cut_date`; on every date up to the cut the
    two must agree. Returns (passed, worst_difference).
    """
    full = signal_fn(returns)
    cut = signal_fn(slice_asof(returns, cut_date))
    both = full.loc[:pd.Timestamp(cut_date)]
    worst = float(np.nanmax(np.abs(both.to_numpy() - cut.to_numpy())))
    return worst <= tolerance, worst


def fit_ok(params: dict) -> bool:
    """False when the GARCH fit is not trustworthy: it did not converge, the
    persistence is pinned against 1, or alpha is so small there is nothing to
    forecast."""
    return bool(
        params["converged"]
        and params["persistence"] < POOR_FIT_PERSISTENCE
        and params["alpha"] >= MIN_ALPHA
    )


def _warning(level: str, code: str, message: str) -> dict:
    """One warning: its level ('info', 'caution', 'serious'), code and words."""
    return {"level": level, "code": code, "message": message}


def result_warnings(test_strategy: dict, params: dict, cost_bps: float,
                    n_history: int, n_test: int) -> list:
    """Warnings for one result, each a dict with level, code and message.

    `test_strategy` holds the strategy's metrics on the unseen window.
    """
    found = []
    if n_history < MIN_HISTORY_DAYS:
        found.append(_warning(
            "serious", "SHORT_HISTORY",
            f"Only {fmt.whole(n_history)} days of prices are available; a year or "
            "more is needed for a result you can lean on."))
    elif n_test < MIN_TEST_DAYS:
        found.append(_warning(
            "caution", "SHORT_TEST",
            f"The unseen window is only {fmt.whole(n_test)} days long, which is "
            "short for judging a strategy."))
    if test_strategy["sharpe"] > HIGH_SHARPE:
        found.append(_warning(
            "serious", "HIGH_SHARPE",
            f"A Sharpe ratio of {fmt.dec2(test_strategy['sharpe'])} on unseen data "
            "is unusually high. Treat it as a likely mistake before treating it as "
            "a discovery."))
    if test_strategy["n_trades"] < MIN_TRADES:
        found.append(_warning(
            "caution", "FEW_TRADES",
            f"The strategy changed its position only "
            f"{fmt.whole(test_strategy['n_trades'])} times in the unseen window, "
            "too few to judge."))
    if cost_bps <= 0:
        found.append(_warning(
            "caution", "ZERO_COST",
            "Trading costs are set to zero, which flatters every active strategy."))
    if not fit_ok(params):
        found.append(_warning(
            "serious", "FIT_POOR",
            "The volatility model did not fit this ticker well (it did not settle, "
            f"or its persistence is {fmt.dec3(params['persistence'])}, or there is "
            "little volatility clustering to forecast), so its forecasts are shaky."))
    return found


def register_trial(seen: set, ticker: str, settings: dict) -> int:
    """Note that this ticker/settings pair was tried; return how many distinct
    pairs have been tried so far. `seen` is a set the caller keeps (the app keeps
    it in session state)."""
    key = (ticker.upper(), tuple(sorted(settings.items())))
    seen.add(key)
    return len(seen)
