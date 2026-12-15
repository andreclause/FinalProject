"""Small builders shared by the tests. Nothing here touches the network."""

import numpy as np
import pandas as pd

from quantlab import simulate_garch


def make_returns(n=1500, seed=1, mu=0.0003, alpha=0.08, beta=0.90):
    """A simulated daily-return Series on business days (known GARCH truth)."""
    values = np.asarray(simulate_garch(n, 2e-6, alpha, beta, mu=mu, seed=seed))
    index = pd.bdate_range("2021-01-04", periods=n, name="date")
    return pd.Series(values, index=index)


def make_prices(n=1500, seed=1, **kwargs):
    """Prices built from make_returns, starting at 100."""
    returns = make_returns(n, seed, **kwargs)
    first = returns.index[0] - pd.offsets.BDay(1)
    path = 100.0 * np.cumprod(1.0 + returns.to_numpy())
    index = pd.DatetimeIndex([first, *returns.index], name="date")
    return pd.Series(np.r_[100.0, path], index=index, name="p")


def tiingo_rows():
    """Three rows shaped like a Tiingo end-of-day answer."""
    return [
        {"date": "2024-03-01T00:00:00.000Z", "adjClose": 100.0, "close": 100.0},
        {"date": "2024-03-04T00:00:00.000Z", "adjClose": 101.5, "close": 101.5},
        {"date": "2024-03-05T00:00:00.000Z", "adjClose": 99.0, "close": 99.0},
    ]


class FakeReply:
    """Stands in for a requests Response."""

    def __init__(self, status=200, rows=None):
        self.status_code = status
        self._rows = rows if rows is not None else tiingo_rows()

    def json(self):
        """The canned rows."""
        return self._rows


class FakeSession:
    """Stands in for `requests`; records the calls made."""

    def __init__(self, reply=None):
        self.reply = reply or FakeReply()
        self.calls = []

    def get(self, url, **kwargs):
        """Record the call and return the canned reply."""
        self.calls.append((url, kwargs))
        return self.reply


def fact(start, end, value, filed, form="10-K", fp="FY"):
    """One fact in the SEC companyfacts shape."""
    row = {"end": end, "val": value, "filed": filed, "form": form, "fp": fp}
    if start:
        row["start"] = start
    return row


def small_facts():
    """A tiny hand-made company: two years, one restatement, one 10-Q, and revenue
    reported under the older tag in 2022 and the newer tag in 2023."""
    m = 1_000_000
    return {"entityName": "Tiny Test Co.", "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            fact("2022-01-01", "2022-12-31", 800 * m, "2023-02-01")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            fact("2023-01-01", "2023-12-31", 1000 * m, "2024-02-01"),
            fact("2023-01-01", "2023-12-31", 990 * m, "2025-02-01"),
            fact("2023-01-01", "2023-03-31", 240 * m, "2023-05-01", "10-Q", "Q1")]}},
        "NetIncomeLoss": {"units": {"USD": [
            fact("2022-01-01", "2022-12-31", 80 * m, "2023-02-01"),
            fact("2023-01-01", "2023-12-31", 100 * m, "2024-02-01")]}},
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
            fact("2022-01-01", "2022-12-31", 90 * m, "2023-02-01"),
            fact("2023-01-01", "2023-12-31", 60 * m, "2024-02-01")]}},
        "Assets": {"units": {"USD": [
            fact(None, "2022-12-31", 900 * m, "2023-02-01"),
            fact(None, "2023-12-31", 1100 * m, "2024-02-01")]}},
        "Liabilities": {"units": {"USD": [
            fact(None, "2022-12-31", 500 * m, "2023-02-01"),
            fact(None, "2023-12-31", 600 * m, "2024-02-01")]}},
        "StockholdersEquity": {"units": {"USD": [
            fact(None, "2022-12-31", 400 * m, "2023-02-01"),
            fact(None, "2023-12-31", 500 * m, "2024-02-01")]}},
    }}}


class SecSession:
    """Stands in for `requests` for SEC EDGAR: the ticker list, then the facts."""

    def __init__(self):
        self.calls = []

    def get(self, url, **kwargs):
        """Answer by URL and record the call."""
        self.calls.append((url, kwargs))
        if url.endswith("company_tickers.json"):
            return FakeReply(rows={"0": {"cik_str": 1234, "ticker": "TINY",
                                         "title": "Tiny Test Co."}})
        return FakeReply(rows=small_facts())
