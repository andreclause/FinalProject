"""
data.py — load prices and check that they are fit to use.

The contract every price table must meet (`validate_prices` checks it):

    index    a DatetimeIndex named "date", sorted, no repeats, no time zone
    columns  one per ticker, each holding the ADJUSTED close (splits and dividends
             already folded in), as floats with no missing values

Everything downstream trusts that contract, so it is checked once, here, at the
boundary, where a problem is cheapest to find.
"""

import pandas as pd

from .settings import MIN_HISTORY_DAYS, SAMPLE_PRICES_FILE, SAMPLE_UNIVERSE_FILE


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return `prices` unchanged if it meets the contract, else raise ValueError
    with a message naming what is wrong."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices need a DatetimeIndex (one row per trading day)")
    if prices.index.tz is not None:
        raise ValueError("prices must not carry a time zone")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices must be sorted from oldest to newest")
    if prices.index.has_duplicates:
        raise ValueError("prices have a date that appears twice")
    if prices.shape[1] == 0 or len(prices) == 0:
        raise ValueError("prices are empty")
    if prices.isna().any().any():
        raise ValueError("prices have missing values")
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")
    return prices


def has_short_history(prices: pd.DataFrame) -> bool:
    """True when there is less than a year of prices (a warning, not an error)."""
    return len(prices) < MIN_HISTORY_DAYS


def slice_asof(frame: pd.DataFrame | pd.Series, date) -> pd.DataFrame | pd.Series:
    """Everything up to and including `date`: what was known at that close.

    This is the only way the project cuts data by date. A copy, so the caller's
    table is never changed.
    """
    return frame.loc[:pd.Timestamp(date)].copy()


def align_prices(columns: dict) -> pd.DataFrame:
    """Join one price Series per ticker on the dates they all have.

    `columns` maps ticker to a Series. Dates that any ticker lacks are dropped (an
    inner join), because a missing price must never be silently filled in.
    """
    joined = pd.concat(columns, axis=1, join="inner").sort_index()
    joined.index.name = "date"
    return validate_prices(joined.dropna())


def to_returns(prices: pd.Series) -> pd.Series:
    """Daily simple returns from adjusted prices (the first day has none)."""
    return prices.pct_change().dropna()


def load_sample_prices() -> pd.DataFrame:
    """The simulated sample: twelve made-up tickers, about six years of days."""
    prices = pd.read_csv(SAMPLE_PRICES_FILE, index_col="date", parse_dates=True)
    return validate_prices(prices)


def load_sample_universe() -> pd.DataFrame:
    """What made each simulated ticker: its true GARCH numbers (a known answer)."""
    return pd.read_csv(SAMPLE_UNIVERSE_FILE)
