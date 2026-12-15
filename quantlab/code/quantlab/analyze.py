"""
analyze.py — one ticker in, one analysis out.

`analyze_ticker` returns a plain dict (the "analysis"): every number the app shows
and every sentence the narrator writes comes from it. It is JSON-safe on purpose,
so it can be saved, sent by the API, or handed to a language model without any
number being re-calculated along the way.

The order of work, and where each guard sits:

    1. returns from adjusted prices
    2. choose the training window by DATE (the first 60% of days) and freeze it
    3. fit GARCH on the training window only              (garch.fit_garch11)
    4. forecast the next day's volatility for every day   (garch.forecast_vol)
    5. turn forecasts into positions                      (garch.vol_target_weights)
    6. hold each position the NEXT day, minus costs       (backtest.apply_positions)
    7. score train and test separately, strategy vs buy-and-hold
    8. truncation test, warnings, headline                (guards)
"""

import math

import numpy as np
import pandas as pd

from . import backtest, garch, guards
from .data import slice_asof, to_returns, validate_prices
from .settings import (
    DEFAULT_SETTINGS,
    HELPED,
    HELPED_MIN_SHARPE_CHANGE,
    HELPED_MIN_VOL_STABILITY,
    HIGH_SHARPE,
    HURT,
    HURT_MAX_DRAWDOWN_REDUCTION,
    HURT_MAX_SHARPE_CHANGE,
    INCONCLUSIVE,
    MIN_HISTORY_DAYS,
    MIN_TEST_DAYS,
    MIN_TRADES,
    NO_CLEAR_DIFFERENCE,
    REBALANCE_BAND,
    ROLL_WINDOW,
    TRADING_DAYS,
    TRAIN_FRACTION,
)


def clean(value):
    """Make `value` JSON-safe: numpy numbers become Python numbers, NaN becomes None,
    and dicts and lists are cleaned all the way down."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def split_date(returns: pd.Series, fraction: float = TRAIN_FRACTION) -> pd.Timestamp:
    """The last training day: the date at `fraction` of the way through `returns`.

    Choosing a DATE (not "60% of whatever data I was handed") matters: the truncation
    test later removes data from the end, and the training window must not move.
    """
    position = max(int(len(returns) * fraction) - 1, 0)
    return returns.index[position]


def build_position(returns: pd.Series, train_end, settings: dict, params=None):
    """The position decided at each close. Returns (position, params, forecast).

    If `params` is None the model is fitted here, on days up to `train_end` only.
    """
    if params is None:
        params = garch.fit_garch11(slice_asof(returns, train_end))
    forecast = garch.forecast_vol(returns, params)
    weights = garch.vol_target_weights(
        forecast, settings["target_vol"], settings["max_leverage"])
    return garch.apply_rebalance_band(weights, REBALANCE_BAND), params, forecast


def prepare(prices: pd.Series, train_end=None) -> dict:
    """Everything that does not depend on the sliders: returns, the split date, the
    fitted (then frozen) model and its forecasts. Fit once, reuse for many settings."""
    validate_prices(prices.to_frame())
    returns = to_returns(prices)
    if train_end is None:
        train_end = split_date(returns)
    train_end = pd.Timestamp(train_end)
    params = garch.fit_garch11(slice_asof(returns, train_end))
    forecast = garch.forecast_vol(returns, params)
    return {"prices": prices, "returns": returns, "train_end": train_end,
            "params": params, "forecast": forecast}


def run_backtest(prepared: dict, settings: dict):
    """Backtest the strategy under `settings`. Returns (frame, results) where
    results[sample] has "strategy", "buy_hold" and "change" for sample in
    ("train", "test")."""
    returns, params = prepared["returns"], prepared["params"]
    position, _, _ = build_position(returns, prepared["train_end"], settings, params)
    frame = backtest.apply_positions(
        position, returns, settings["cost_bps"], prepared["train_end"])
    results = {}
    for sample in ("train", "test"):
        part = frame[frame["sample"] == sample]
        raw = returns.loc[part.index]
        strategy = backtest.metrics(part["net_return"], part["turnover"])
        hold = backtest.metrics(raw)
        results[sample] = {"strategy": strategy, "buy_hold": hold,
                           "change": compare(strategy, hold)}
    return frame, results


def compare(strategy: dict, hold: dict) -> dict:
    """What the strategy changed relative to buy-and-hold.

    sharpe_change: strategy Sharpe minus buy-and-hold Sharpe.
    drawdown_reduction: buy-and-hold max drawdown minus the strategy's (positive is
        better). vol_stability_gain: 1 - (strategy vol_cv / buy-and-hold vol_cv),
        positive means a steadier ride; None when it cannot be computed.
    """
    stability = None
    if not (math.isnan(strategy["vol_cv"]) or math.isnan(hold["vol_cv"])
            or hold["vol_cv"] == 0):
        stability = 1.0 - strategy["vol_cv"] / hold["vol_cv"]
    return {
        "sharpe_change": strategy["sharpe"] - hold["sharpe"],
        "drawdown_reduction": hold["max_drawdown"] - strategy["max_drawdown"],
        "vol_stability_gain": stability,
    }


def headline_for(change: dict, test_strategy: dict, n_test: int, params: dict) -> str:
    """The verdict: one of HELPED, NO_CLEAR_DIFFERENCE, HURT, INCONCLUSIVE.

    Decided here, by thresholds in settings.py, never by the narrator. Inconclusive
    wins whenever the evidence is too thin to call (short test window, poor fit,
    too few trades, or a number that could not be computed).
    """
    if (n_test < MIN_TEST_DAYS or not guards.fit_ok(params)
            or test_strategy["n_trades"] < MIN_TRADES
            or change["vol_stability_gain"] is None):
        return INCONCLUSIVE
    if (change["sharpe_change"] <= HURT_MAX_SHARPE_CHANGE
            or change["drawdown_reduction"] <= HURT_MAX_DRAWDOWN_REDUCTION):
        return HURT
    if (change["vol_stability_gain"] >= HELPED_MIN_VOL_STABILITY
            and change["sharpe_change"] >= HELPED_MIN_SHARPE_CHANGE
            and change["drawdown_reduction"] >= 0):
        return HELPED
    return NO_CLEAR_DIFFERENCE


def _window(index: pd.Index) -> dict:
    """Start, end and length of a run of dates."""
    return {"start": index[0].strftime("%Y-%m-%d"),
            "end": index[-1].strftime("%Y-%m-%d"), "n_days": int(len(index))}


def analyze_ticker(prices: pd.Series, ticker: str, settings: dict | None = None,
                   data_info: dict | None = None, prepared: dict | None = None,
                   peers: dict | None = None, trials: int = 1) -> dict:
    """Run the whole analysis for one ticker and return it as a JSON-safe dict.

    `data_info` says where the prices came from (source, provider, simulated,
    cached, fetched). `peers` is the comparison from universe.peer_summary, if any.
    """
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    prepared = prepared or prepare(prices)
    frame, results = run_backtest(prepared, settings)
    returns, params = prepared["returns"], prepared["params"]
    train_end = prepared["train_end"]

    test = results["test"]
    n_test = test["strategy"]["n_days"]
    n_history = len(prices)
    root = float(np.sqrt(TRADING_DAYS))

    cut_date = frame.index[frame["sample"] == "test"][max(n_test // 2, 0)]
    passed, worst = guards.truncation_test(
        lambda cut: build_position(cut, train_end, settings, params)[0],
        returns, cut_date)

    warnings = guards.result_warnings(
        test["strategy"], params, settings["cost_bps"], n_history, n_test)
    if not passed:
        warnings.append({"level": "serious", "code": "LOOKAHEAD",
                         "message": "The look-ahead test failed: the signal changed "
                                    "when future data was removed."})
    headline = headline_for(test["change"], test["strategy"], n_test, params)

    analysis = {
        "ticker": ticker.upper(),
        "data": {"start": prices.index[0].strftime("%Y-%m-%d"),
                 "end": prices.index[-1].strftime("%Y-%m-%d"),
                 "n_days": n_history, **(data_info or {})},
        "settings": {**settings, "rebalance_band": REBALANCE_BAND,
                     "rolling_window_days": ROLL_WINDOW, "trading_days": TRADING_DAYS,
                     "high_sharpe_warn": HIGH_SHARPE, "min_trades": MIN_TRADES,
                     "min_history_days": MIN_HISTORY_DAYS,
                     "train_fraction": TRAIN_FRACTION},
        "windows": {"train": _window(frame.index[frame["sample"] == "train"]),
                    "test": _window(frame.index[frame["sample"] == "test"])},
        "risk": {
            "realized_ann_vol": float(returns.std() * root),
            "recent_ann_vol": float(returns.tail(ROLL_WINDOW).std() * root),
            "forecast_ann_vol_next_day": float(prepared["forecast"].iloc[-1] * root),
            "garch": {k: params[k] for k in ("alpha", "beta", "persistence",
                                             "converged")},
        },
        "results": results,
        "guards": {"truncation_passed": bool(passed),
                   "truncation_cut_date": cut_date.strftime("%Y-%m-%d"),
                   "truncation_worst_difference": worst},
        "peers": peers,
        "warnings": warnings,
        "headline": headline,
        "trials": int(trials),
    }
    return clean(analysis)
