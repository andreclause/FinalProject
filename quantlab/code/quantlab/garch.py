"""
garch.py — GARCH(1,1): forecast tomorrow's volatility, then size the position.

Volatility clusters: calm days follow calm days and stormy days follow stormy days.
GARCH(1,1) captures that with one rule for the variance of day t, given everything
up to day t-1:

    sigma2[t] = omega + alpha * eps[t-1]**2 + beta * sigma2[t-1]

`eps` is yesterday's surprise (the return minus its average). Alpha is how much one
big surprise matters, beta is how long it lingers, and alpha + beta (the
persistence) near 1 means storms last a long time.

Volatility targeting turns the forecast into a position: hold less when tomorrow is
forecast to be stormy, more when calm, so the ride stays about the same.

The one rule of this file: the forecast made at the close of day t is a forecast
for day t+1 and uses nothing later than day t. Shifting it into a position is the
job of backtest.apply_positions, and only that function.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from .settings import REBALANCE_BAND, TRADING_DAYS

SCALE = 100.0            # fit on percent returns: optimizers behave near 1, not 1e-4
MAX_PERSISTENCE = 0.9999    # alpha + beta must stay below 1 (a stationary variance)
BURN_IN = 200            # simulated days thrown away so the start is not special


def simulate_garch(n: int, omega: float, alpha: float, beta: float,
                   mu: float = 0.0, seed: int = 0) -> np.ndarray:
    """`n` daily returns from a GARCH(1,1) whose parameters we know.

    Used to test the fit (can it recover the numbers we put in?) and to make the
    sample data. The same seed always gives the same returns.
    """
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + BURN_IN)
    variance = omega / (1.0 - alpha - beta)
    returns = np.empty(n + BURN_IN)
    for t in range(n + BURN_IN):
        eps = np.sqrt(variance) * shocks[t]
        returns[t] = mu + eps
        variance = omega + alpha * eps**2 + beta * variance
    return returns[BURN_IN:]


def _variance_path(eps: np.ndarray, omega: float, alpha: float, beta: float,
                   start: float) -> np.ndarray:
    """sigma2[t] for every day, from the recursion above.

    The recursion `y[t] = beta * y[t-1] + x[t]` is a linear filter, so scipy's
    `lfilter` runs it in one call instead of a Python loop.
    """
    drive = np.empty(len(eps))
    drive[0] = start
    drive[1:] = omega + alpha * eps[:-1] ** 2
    return lfilter([1.0], [1.0, -beta], drive)


def _negative_log_likelihood(params: np.ndarray, eps: np.ndarray,
                             start: float) -> float:
    """Minus the Gaussian log-likelihood of `eps` under (omega, alpha, beta)."""
    omega, alpha, beta = params
    sigma2 = _variance_path(eps, omega, alpha, beta, start)
    if np.any(sigma2 <= 0) or not np.all(np.isfinite(sigma2)):
        return 1e12
    return 0.5 * float(np.sum(np.log(sigma2) + eps**2 / sigma2))


def fit_garch11(returns) -> dict:
    """Fit GARCH(1,1) to daily `returns` by maximum likelihood.

    Returns `mu` (average daily return), `omega`, `alpha`, `beta`, `persistence`
    (alpha + beta), `converged` (did the optimizer finish) and `n` (days used).
    Returns are in plain decimals (0.01 is one percent). Fit this on the training
    window only, then freeze the result.
    """
    scaled = np.asarray(returns, dtype=float) * SCALE
    mu = float(scaled.mean())
    eps = scaled - mu
    start = float(eps.var())
    guess = np.array([start * 0.05, 0.05, 0.90])
    result = minimize(
        _negative_log_likelihood, guess, args=(eps, start), method="SLSQP",
        bounds=[(1e-8, None), (0.0, 1.0), (0.0, 1.0)],
        constraints=[{"type": "ineq",
                      "fun": lambda p: MAX_PERSISTENCE - p[1] - p[2]}],
    )
    omega, alpha, beta = (float(value) for value in result.x)
    return {
        "mu": mu / SCALE,
        "omega": omega / SCALE**2,
        "alpha": alpha,
        "beta": beta,
        "persistence": alpha + beta,
        "converged": bool(result.success),
        "n": int(len(eps)),
    }


def forecast_vol(returns: pd.Series, params: dict) -> pd.Series:
    """Forecast of the *next* day's volatility, made at the close of each day.

    The value at date t is the daily volatility forecast for day t+1, using the
    frozen `params` and returns up to and including day t. Nothing later is used.
    """
    eps = returns.to_numpy(dtype=float) - params["mu"]
    omega, alpha, beta = params["omega"], params["alpha"], params["beta"]
    long_run = omega / (1.0 - alpha - beta)
    today = _variance_path(eps, omega, alpha, beta, long_run)
    tomorrow = omega + alpha * eps**2 + beta * today
    return pd.Series(np.sqrt(tomorrow), index=returns.index, name="forecast_vol")


def vol_target_weights(forecast: pd.Series, target_ann_vol: float,
                       max_leverage: float) -> pd.Series:
    """How much to hold: target volatility divided by forecast volatility.

    Both are converted to the same units (daily). Never negative, never above
    `max_leverage`. A forecast of 30% a year with a 15% target holds half.
    """
    target_daily = target_ann_vol / np.sqrt(TRADING_DAYS)
    weights = (target_daily / forecast).clip(lower=0.0, upper=max_leverage)
    weights.name = "weight"
    return weights


def apply_rebalance_band(weights: pd.Series,
                         band: float = REBALANCE_BAND) -> pd.Series:
    """Keep yesterday's position unless the new target is more than `band` away.

    Without this, the target changes a little every day and every little change
    costs money. The loop only looks backward (at the position already held), so
    it cannot see the future.
    """
    held = np.empty(len(weights))
    current = 0.0
    for i, target in enumerate(weights.to_numpy(dtype=float)):
        if i == 0 or abs(target - current) > band:
            current = target
        held[i] = current
    return pd.Series(held, index=weights.index, name="weight")


def term_vol(next_day_vol: float, params: dict, days: int) -> float:
    """Average yearly volatility GARCH expects over the next `days` trading days.

    Tomorrow's variance drifts back to the long-run variance at the rate of the
    persistence, so a one-month option and a one-year option see different
    volatilities from the same model:

        E[var(t+i)] = long_run + persistence**(i-1) * (var(t+1) - long_run)
    """
    persistence = params["persistence"]
    long_run = params["omega"] / (1.0 - persistence)
    first = next_day_vol**2
    steps = np.arange(max(int(days), 1))
    average = long_run + (first - long_run) * float(np.mean(persistence**steps))
    return float(np.sqrt(average * TRADING_DAYS))
