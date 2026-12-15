"""
pairs.py — two tickers that move together: trade the gap when it stretches.

The steps, each with its own guard:

  1. On the TRAINING window only, regress log(A) on log(B). The slope is the hedge
     ratio; what is left over is the spread.
  2. Engle-Granger: is that spread stationary (does it come back)? An augmented
     Dickey-Fuller statistic below the critical value says yes. If not, there is
     nothing to trade and the verdict is inconclusive.
  3. Fit an Ornstein-Uhlenbeck process to the training spread: its mean, its
     spread of values, and its half-life (how fast a gap closes).
  4. Freeze all of that. On every day, z = (spread - mean) / standard deviation.
     Short the spread when z > 2, buy it when z < -2, close when |z| < 0.5.
  5. Hold each position the NEXT day, minus costs (backtest.apply_positions, the
     same single shift as the rest of the project).
  6. On the unseen window, test the frozen spread again: did the relationship hold?
"""

import numpy as np
import pandas as pd

from . import backtest, guards
from .analyze import clean, split_date
from .data import align_prices, slice_asof, to_returns
from .settings import (
    DF_CRITICAL,
    EG_CRITICAL,
    HIGH_SHARPE,
    INCONCLUSIVE,
    MIN_TEST_DAYS,
    PAIR_ENTRY_Z,
    PAIR_EXIT_Z,
    PAIR_FAILED,
    PAIR_MAX_HALF_LIFE,
    PAIR_MIN_SHARPE,
    PAIR_MIN_TRADES,
    PAIR_WEAK,
    PAIR_WORKED,
)


def adf_stat(series, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic, no constant (the series should already
    be centred). Regress the change on yesterday's level plus `lags` past changes;
    the t-statistic on the level is the test. More negative = more mean-reverting.
    """
    level = np.asarray(series, dtype=float)
    change = np.diff(level)
    n = len(change)
    target = change[lags:]
    columns = [level[lags:-1]] + [change[lags - i:n - i] for i in range(1, lags + 1)]
    design = np.column_stack(columns)
    coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    dof = len(target) - design.shape[1]
    variance = resid @ resid / dof
    cov = variance * np.linalg.inv(design.T @ design)
    return float(coef[0] / np.sqrt(cov[0, 0]))


def engle_granger(log_a: pd.Series, log_b: pd.Series) -> dict:
    """Hedge ratio, intercept and the Engle-Granger test on the residual spread."""
    beta, intercept = np.polyfit(log_b.to_numpy(), log_a.to_numpy(), 1)
    spread = log_a - beta * log_b - intercept
    stat = adf_stat(spread)
    return {"beta": float(beta), "intercept": float(intercept), "adf_stat": stat,
            "critical": dict(EG_CRITICAL), "level": 0.05,
            "cointegrated": bool(stat < EG_CRITICAL["5%"])}


def fit_ou(spread: pd.Series) -> dict:
    """Ornstein-Uhlenbeck fit by its exact AR(1) form: s[t+1] = a + b s[t] + noise.

    theta = -ln(b) (speed, per day), mean = a / (1 - b), the long-run standard
    deviation = noise sd / sqrt(1 - b**2), half-life = ln(2) / theta days.
    `valid` is False unless 0 < b < 1 (otherwise the spread does not revert).
    """
    values = spread.to_numpy(dtype=float)
    b, a = np.polyfit(values[:-1], values[1:], 1)
    valid = bool(0.0 < b < 1.0)
    noise = values[1:] - (a + b * values[:-1])
    if not valid:
        return {"theta": None, "mean": float(values.mean()),
                "sd": float(values.std()), "half_life": None, "b": float(b),
                "valid": False}
    theta = -np.log(b)
    return {"theta": float(theta), "mean": float(a / (1.0 - b)),
            "sd": float(noise.std(ddof=2) / np.sqrt(1.0 - b**2)),
            "half_life": float(np.log(2.0) / theta), "b": float(b), "valid": True}


def simulate_ou(n: int, theta: float, mean: float, sd: float, start: float = 0.0,
                seed: int = 0) -> np.ndarray:
    """An exact Ornstein-Uhlenbeck path with long-run standard deviation `sd`."""
    rng = np.random.default_rng(seed)
    keep = np.exp(-theta)
    noise = sd * np.sqrt(1.0 - keep**2) * rng.standard_normal(n)
    path = np.empty(n)
    level = start
    for i in range(n):
        level = mean + (level - mean) * keep + noise[i]
        path[i] = level
    return path


def zscore_positions(z: pd.Series, entry: float = PAIR_ENTRY_Z,
                     exit_z: float = PAIR_EXIT_Z) -> pd.Series:
    """Position in the spread decided at each close: +1 bought, -1 sold, 0 none.

    Open when |z| passes `entry`, close when |z| falls inside `exit_z`, otherwise
    keep what is held. The loop only looks at today's z and the position already
    held, so it cannot see the future.
    """
    held = np.zeros(len(z))
    current = 0.0
    for i, value in enumerate(z.to_numpy(dtype=float)):
        if np.isnan(value):
            current = 0.0
        elif current == 0.0 and value > entry:
            current = -1.0
        elif current == 0.0 and value < -entry:
            current = 1.0
        elif current != 0.0 and abs(value) < exit_z:
            current = 0.0
        held[i] = current
    return pd.Series(held, index=z.index, name="position")


def spread_returns(prices_a: pd.Series, prices_b: pd.Series, beta: float) -> pd.Series:
    """Daily return of owning the spread (one unit of A against beta units of B),
    per dollar of total position (both legs counted)."""
    return ((to_returns(prices_a) - beta * to_returns(prices_b))
            / (1.0 + abs(beta)))


def pair_headline(test: dict, n_test: int, cointegrated: bool, ou_valid: bool,
                  held: bool) -> str:
    """The verdict for a pair, decided by settings.py thresholds. "worked" also
    needs the relationship to have held on the unseen window: profit from a pair
    that broke apart is luck, not the strategy."""
    if (not cointegrated or not ou_valid or n_test < MIN_TEST_DAYS
            or test["n_trades"] < PAIR_MIN_TRADES):
        return INCONCLUSIVE
    if test["total_return"] <= 0:
        return PAIR_FAILED
    if held and test["sharpe"] >= PAIR_MIN_SHARPE:
        return PAIR_WORKED
    return PAIR_WEAK


def pair_warnings(eg: dict, ou: dict, held: bool, test: dict, cost_bps: float) -> list:
    """Plain-language warnings for a pair result."""
    found = []
    if not eg["cointegrated"]:
        found.append({"level": "serious", "code": "NOT_COINTEGRATED",
                      "message": "On the training window the two prices did not "
                                 "pass the cointegration test, so there is no stable "
                                 "gap to trade."})
    elif not held:
        found.append({"level": "serious", "code": "BROKE_IN_TEST",
                      "message": "The relationship did not hold on the unseen "
                                 "window: the frozen spread stopped coming back."})
    if ou["valid"] and ou["half_life"] > PAIR_MAX_HALF_LIFE:
        found.append({"level": "caution", "code": "SLOW_REVERSION",
                      "message": "Gaps close slowly here, so trades are held a long "
                                 "time and more can go wrong while they are open."})
    if test["n_trades"] < PAIR_MIN_TRADES:
        found.append({"level": "caution", "code": "FEW_TRADES",
                      "message": "Too few trades on the unseen window to judge."})
    if test["sharpe"] > HIGH_SHARPE:
        found.append({"level": "serious", "code": "HIGH_SHARPE",
                      "message": "A Sharpe ratio this high usually means a mistake."})
    if cost_bps <= 0:
        found.append({"level": "caution", "code": "ZERO_COST",
                      "message": "Trading costs are set to zero, which flatters "
                                 "every active strategy."})
    return found


def analyze_pair(prices_a: pd.Series, prices_b: pd.Series, name_a: str, name_b: str,
                 cost_bps: float, entry: float = PAIR_ENTRY_Z,
                 exit_z: float = PAIR_EXIT_Z, data_info: dict | None = None):
    """Run the whole pairs analysis. Returns (analysis dict, daily frame)."""
    both = align_prices({name_a: prices_a, name_b: prices_b})
    logs = np.log(both)
    train_end = split_date(logs.iloc[1:])
    train = slice_asof(logs, train_end)
    eg = engle_granger(train[name_a], train[name_b])
    spread = logs[name_a] - eg["beta"] * logs[name_b] - eg["intercept"]
    ou = fit_ou(slice_asof(spread, train_end))

    def signal(series):
        """Positions from a spread, using only the frozen training numbers."""
        return zscore_positions((series - ou["mean"]) / ou["sd"], entry, exit_z)

    position = signal(spread).iloc[1:]
    returns = spread_returns(both[name_a], both[name_b], eg["beta"])
    frame = backtest.apply_positions(position, returns, cost_bps, train_end)
    frame["z"] = ((spread - ou["mean"]) / ou["sd"]).reindex(frame.index)
    results = {}
    for sample in ("train", "test"):
        part = frame[frame["sample"] == sample]
        results[sample] = backtest.metrics(part["net_return"], part["turnover"])
    test_spread = spread.loc[frame.index[frame["sample"] == "test"]] - ou["mean"]
    test_stat = adf_stat(test_spread)
    held = bool(test_stat < DF_CRITICAL["5%"])
    cut = frame.index[frame["sample"] == "test"][len(test_spread) // 2]
    passed, worst = guards.truncation_test(signal, spread, cut)
    n_test = results["test"]["n_days"]
    analysis = {
        "pair": [name_a, name_b],
        "data": {"start": both.index[0].strftime("%Y-%m-%d"),
                 "end": both.index[-1].strftime("%Y-%m-%d"),
                 "n_days": len(both), **(data_info or {})},
        "settings": {"entry_z": entry, "exit_z": exit_z, "cost_bps": cost_bps},
        "windows": {"train_end": pd.Timestamp(train_end).strftime("%Y-%m-%d"),
                    "test_start": frame.index[frame["sample"] == "test"][0]
                    .strftime("%Y-%m-%d"), "test_days": n_test},
        "cointegration": eg, "ou": ou,
        "test_check": {"df_stat": test_stat, "critical": dict(DF_CRITICAL),
                       "level": 0.05, "held": held},
        "results": results,
        "guards": {"truncation_passed": bool(passed),
                   "truncation_cut_date": cut.strftime("%Y-%m-%d"),
                   "truncation_worst_difference": worst},
        "warnings": pair_warnings(eg, ou, held, results["test"], cost_bps),
        "headline": pair_headline(results["test"], n_test, eg["cointegrated"],
                                  ou["valid"], held),
    }
    if not passed:
        analysis["warnings"].append({
            "level": "serious", "code": "LOOKAHEAD",
            "message": "The look-ahead test failed: the signal changed when future "
                       "data was removed."})
    return clean(analysis), frame
