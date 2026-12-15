"""
extract.py — fetch live prices from Tiingo, and remember what was fetched.

One request per ticker goes to Tiingo's end-of-day endpoint, which returns the
adjusted close (`adjClose`: splits and dividends folded in). The answer is saved in
data/live/ so asking again does not spend another request: a free Tiingo account
allows only a few dozen requests an hour.

    fetch_prices("SPY")      one ticker, from the cache if it is there
    fetch_universe([...])    several tickers, aligned on their common dates

Every failure raises FetchError with a message meant for a person, never a stack
trace. Check Tiingo's current terms and limits before relying on this: free
accounts are for personal use and limits change.
"""

import json
import os
from datetime import date

import pandas as pd
import requests

from .data import align_prices
from .settings import (
    LIVE_DIR,
    LIVE_START,
    PROVIDER,
    REQUEST_TIMEOUT,
    TIINGO_URL,
    get_api_key,
)


class FetchError(Exception):
    """A live price request failed; the message says why, in plain words."""


def cache_path(ticker: str) -> str:
    """Where the saved prices for `ticker` live (a CSV; a .json note sits beside it)."""
    safe = "".join(ch for ch in ticker.upper() if ch.isalnum() or ch in "-_")
    return os.path.join(LIVE_DIR, f"{safe}.csv")


def parse_tiingo(rows: list) -> pd.Series:
    """Turn Tiingo's JSON rows into a Series of adjusted closes indexed by date.

    Each row looks like {"date": "2024-03-01T00:00:00.000Z", "adjClose": 179.66, ...}.
    """
    if not rows:
        raise FetchError("Tiingo returned no prices for that ticker and date range.")
    try:
        dates = pd.to_datetime([row["date"] for row in rows], utc=True)
        closes = [float(row["adjClose"]) for row in rows]
    except (KeyError, TypeError, ValueError) as problem:
        raise FetchError(f"Tiingo's answer had an unexpected shape ({problem}).")
    days = dates.tz_localize(None).normalize()
    series = pd.Series(closes, index=days, name="adj_close")
    series.index.name = "date"
    return series[~series.index.duplicated(keep="last")].sort_index()


def _explain(status: int, ticker: str) -> str:
    """A plain-words reason for an HTTP status."""
    reasons = {
        401: "Tiingo rejected the API key. Check TIINGO_API_KEY in your .env file.",
        403: "Tiingo refused the request. Your account may not cover this ticker.",
        404: f"Tiingo does not know a ticker called {ticker!r}. Check the spelling.",
        429: "Tiingo's request limit was reached. Try again later (free accounts "
             "allow only a few dozen requests an hour); saved tickers still work.",
    }
    return reasons.get(status, f"Tiingo answered with an error (status {status}).")


def fetch_prices(ticker: str, start: str = LIVE_START, end: str | None = None,
                 use_cache: bool = True, session=None) -> pd.Series:
    """Adjusted closes for `ticker`, from the cache if saved, else from Tiingo.

    A saved ticker is returned without any request. `session` lets a test hand in a
    fake instead of the network.
    """
    path = cache_path(ticker)
    if use_cache and os.path.exists(path):
        return pd.read_csv(path, index_col="date", parse_dates=True)["adj_close"]

    key = get_api_key()
    end = end or date.today().isoformat()
    caller = session or requests
    try:
        reply = caller.get(
            TIINGO_URL.format(ticker=ticker.upper()),
            params={"startDate": start, "endDate": end},
            headers={"Authorization": f"Token {key}",
                     "Content-Type": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as problem:
        raise FetchError(f"Could not reach {PROVIDER}: {problem}")
    if reply.status_code != 200:
        raise FetchError(_explain(reply.status_code, ticker))

    prices = parse_tiingo(reply.json())
    os.makedirs(LIVE_DIR, exist_ok=True)
    prices.to_csv(path)
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as note:
        json.dump({"ticker": ticker.upper(), "provider": PROVIDER,
                   "fetched": date.today().isoformat(), "start": start, "end": end},
                  note)
    return prices


def fetched_on(ticker: str) -> str | None:
    """The day the saved prices for `ticker` were fetched, or None if not saved."""
    note = cache_path(ticker).replace(".csv", ".json")
    if not os.path.exists(note):
        return None
    with open(note, encoding="utf-8") as handle:
        return json.load(handle).get("fetched")


def fetch_universe(tickers: list, **kwargs) -> pd.DataFrame:
    """Prices for several tickers on the dates they share, one column each."""
    return align_prices({ticker: fetch_prices(ticker, **kwargs) for ticker in tickers})


def saved_tickers(tickers: list) -> list:
    """The subset of `tickers` whose prices are already saved on disk."""
    return [ticker for ticker in tickers if os.path.exists(cache_path(ticker))]
