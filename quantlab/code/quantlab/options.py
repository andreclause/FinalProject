"""
options.py — what the volatility forecast means for option prices.

Three ways to the same number, each a check on the others:

  * GBM: simulate many possible price paths (geometric Brownian motion).
  * Black-Scholes: the closed-form price of a European option on such a path.
  * Monte Carlo: average the discounted payoff over simulated paths. With enough
    paths it must land on the Black-Scholes price, inside its confidence interval.
    If it does not, one of the two is coded wrong.

The volatility that goes in comes from the GARCH model (garch.term_vol), so this
tab answers "what is that volatility forecast worth as an option?" These are MODEL
prices under Black-Scholes assumptions (constant volatility, lognormal prices, no
dividends), not market quotes.
"""

import numpy as np
from scipy.stats import norm

from .settings import (
    CALENDAR_DAYS,
    CONFIDENCE,
    MC_COUNTS,
    TRADING_DAYS,
    Z_CONFIDENCE,
)

CALL = "call"
PUT = "put"


def simulate_gbm(s0: float, mu: float, sigma: float, years: float, steps: int,
                 n_paths: int, seed: int = 0) -> np.ndarray:
    """Price paths of geometric Brownian motion, one row per path.

    Column 0 is today's price `s0`; each step multiplies by
    exp((mu - sigma**2 / 2) dt + sigma sqrt(dt) Z) with Z standard normal.
    """
    dt = years / steps
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_paths, steps))
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    paths = s0 * np.exp(np.cumsum(log_steps, axis=1))
    return np.hstack([np.full((n_paths, 1), float(s0)), paths])


def black_scholes(s: float, k: float, t: float, r: float, sigma: float,
                  kind: str = CALL) -> dict:
    """Black-Scholes price and delta of a European call or put.

    s spot, k strike, t years to expiry, r yearly risk-free rate (continuous),
    sigma yearly volatility.
    """
    root_t = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / root_t
    d2 = d1 - root_t
    discount = np.exp(-r * t)
    if kind == CALL:
        price = s * norm.cdf(d1) - k * discount * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = k * discount * norm.cdf(-d2) - s * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
    return {"price": float(price), "delta": float(delta)}


def monte_carlo_price(s: float, k: float, t: float, r: float, sigma: float,
                      kind: str = CALL, n_paths: int = 20_000, seed: int = 0) -> dict:
    """Monte Carlo price: the average discounted payoff over simulated prices at
    expiry, with a 95% confidence interval.

    Antithetic variates: every draw Z is paired with -Z, which cancels much of the
    noise. The standard error is computed on the pair averages, which are
    independent of each other.
    """
    half = max(n_paths // 2, 1)
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal(half)
    draws = np.concatenate([draws, -draws])
    terminal = s * np.exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * draws)
    payoff = np.maximum(terminal - k, 0.0) if kind == CALL else np.maximum(
        k - terminal, 0.0)
    discounted = np.exp(-r * t) * payoff
    pairs = 0.5 * (discounted[:half] + discounted[half:])
    price = float(pairs.mean())
    stderr = float(pairs.std(ddof=1) / np.sqrt(half)) if half > 1 else 0.0
    return {"price": price, "stderr": stderr,
            "ci_low": price - Z_CONFIDENCE * stderr,
            "ci_high": price + Z_CONFIDENCE * stderr, "n_paths": int(2 * half)}


def parity_gap(call: float, put: float, s: float, k: float, t: float,
               r: float) -> float:
    """Put-call parity says call - put = s - k exp(-r t). Returns how far off."""
    return float(call - put - (s - k * np.exp(-r * t)))


def convergence(s: float, k: float, t: float, r: float, sigma: float,
                kind: str = CALL, counts: list = MC_COUNTS, seed: int = 0) -> list:
    """Monte Carlo estimates at growing path counts, each with its interval."""
    return [monte_carlo_price(s, k, t, r, sigma, kind, n, seed + i)
            for i, n in enumerate(counts)]


def option_analysis(ticker: str, spot: float, garch_vol: float, realized_vol: float,
                    strike_pct: float, days: int, kind: str, n_paths: int,
                    rate: float, fit_trusted: bool, seed: int = 0) -> dict:
    """The option-pricing analysis for one ticker, as plain numbers.

    `garch_vol` is the model's average yearly volatility over the option's life;
    `realized_vol` is the past year's, priced alongside to show how much the
    choice of volatility matters.
    """
    years = days / CALENDAR_DAYS
    strike = spot * strike_pct
    sigma = garch_vol if fit_trusted else realized_vol
    model = black_scholes(spot, strike, years, rate, sigma, kind)
    other = PUT if kind == CALL else CALL
    partner = black_scholes(spot, strike, years, rate, sigma, other)
    calls = (model, partner) if kind == CALL else (partner, model)
    simulated = monte_carlo_price(spot, strike, years, rate, sigma, kind, n_paths, seed)
    inside = simulated["ci_low"] <= model["price"] <= simulated["ci_high"]
    warnings = []
    if not fit_trusted:
        warnings.append({
            "level": "caution", "code": "FIT_POOR",
            "message": "The volatility model did not fit this ticker well, so the "
                       "past year's volatility is used instead of its forecast."})
    if not inside:
        warnings.append({
            "level": "serious", "code": "MC_MISMATCH",
            "message": "Monte Carlo and Black-Scholes disagree by more than "
                       "sampling error explains; one of them is wrong."})
    return {
        "ticker": ticker, "kind": kind, "spot": float(spot), "strike": float(strike),
        "strike_pct": float(strike_pct), "days": int(days), "years": years,
        "rate": float(rate), "sigma": float(sigma), "garch_vol": float(garch_vol),
        "realized_vol": float(realized_vol), "sigma_source":
            "GARCH forecast" if fit_trusted else "past year (realized)",
        "black_scholes": model,
        "black_scholes_realized": black_scholes(
            spot, strike, years, rate, realized_vol, kind),
        "monte_carlo": simulated, "confidence": CONFIDENCE,
        "bs_inside_ci": bool(inside),
        "parity_gap": parity_gap(calls[0]["price"], calls[1]["price"], spot, strike,
                                 years, rate),
        "convergence": convergence(spot, strike, years, rate, sigma, kind,
                                   seed=seed + 1),
        "trading_days": TRADING_DAYS, "warnings": warnings,
    }
