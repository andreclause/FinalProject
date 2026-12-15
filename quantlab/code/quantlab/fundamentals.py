"""
fundamentals.py — what the company reported: line items and ratios from SEC filings.

SEC EDGAR publishes every listed company's XBRL financial data as JSON, free and
without a key. Two requests per company, both saved in data/live/:

    company_tickers.json             ticker -> CIK (the SEC's company number)
    companyfacts/CIK##########.json  every tagged number the company has filed

The SEC asks every program to identify itself (SEC_USER_AGENT in .env) and to stay
under 10 requests a second; saving answers keeps this well under.

From the facts, `annual_table` keeps annual 10-K values only, and when a number was
filed more than once (a later 10-K repeats and sometimes restates last year), the
most recently filed value wins. Then the ratios an accountant reads first:

    net margin            net income / revenue
    return on equity      net income / year-end equity
    liabilities / assets  how much of the balance sheet is owed
    cash conversion       operating cash flow / net income
    accruals ratio        (net income - operating cash flow) / average total assets

High accruals or weak cash conversion mean earnings ran ahead of cash: a classic
earnings-quality flag. A flag is a reason to read the notes, not a verdict.
"""

import json
import os

import pandas as pd
import requests

from .analyze import clean
from .extract import FetchError
from .settings import (
    FUNDAMENTAL_YEARS,
    HIGH_ACCRUALS,
    LIVE_DIR,
    MIN_CASH_CONVERSION,
    REQUEST_TIMEOUT,
    SEC_DIR,
    SEC_FACTS_URL,
    SEC_INSTANT,
    SEC_TAGS,
    SEC_TICKERS_URL,
    get_sec_user_agent,
)

ANNUAL_FORMS = ("10-K", "10-K/A")
MILLION = 1_000_000.0


def _get_json(url: str, path: str, session=None):
    """JSON from `path` if saved, else from `url` (then saved to `path`)."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    caller = session or requests
    try:
        reply = caller.get(url, headers={"User-Agent": get_sec_user_agent()},
                           timeout=REQUEST_TIMEOUT)
    except requests.RequestException as problem:
        raise FetchError(f"Could not reach SEC EDGAR: {problem}")
    if reply.status_code == 404:
        raise FetchError("SEC EDGAR has no data for that company.")
    if reply.status_code in (403, 429):
        raise FetchError("SEC EDGAR refused the request. Check SEC_USER_AGENT in "
                         ".env, wait a minute, and try again.")
    if reply.status_code != 200:
        raise FetchError(f"SEC EDGAR answered with an error (status "
                         f"{reply.status_code}).")
    data = reply.json()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return data


def lookup_cik(ticker: str, session=None) -> int:
    """The SEC's company number for `ticker` (FetchError if it has none)."""
    table = _get_json(SEC_TICKERS_URL, os.path.join(LIVE_DIR, "sec_tickers.json"),
                      session)
    for row in table.values():
        if row["ticker"].upper() == ticker.upper():
            return int(row["cik_str"])
    raise FetchError(f"{ticker.upper()} is not in the SEC's company list. Funds and "
                     "ETFs (like SPY) do not file company financial statements.")


def fetch_company_facts(ticker: str, session=None) -> dict:
    """Every XBRL fact `ticker` has filed, saved after the first request."""
    cik = lookup_cik(ticker, session)
    return _get_json(SEC_FACTS_URL.format(cik=cik),
                     os.path.join(SEC_DIR, f"CIK{cik:010d}.json"), session)


def annual_values(facts: dict, tags: list, instant: bool) -> pd.Series:
    """One value per fiscal year-end for the first of `tags` that has it.

    Keeps annual 10-K facts only; for income and cash-flow items (not `instant`)
    the period must be about a year long. When a year was filed more than once, the
    latest filing wins.
    """
    found = []
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for rank, tag in enumerate(tags):
        for row in gaap.get(tag, {}).get("units", {}).get("USD", []):
            if row.get("form") not in ANNUAL_FORMS or row.get("fp") != "FY":
                continue
            if not instant:
                if "start" not in row:
                    continue
                length = (pd.Timestamp(row["end"]) - pd.Timestamp(row["start"])).days
                if not 330 <= length <= 400:
                    continue
            found.append({"end": pd.Timestamp(row["end"]), "filed": row["filed"],
                          "rank": rank, "value": float(row["val"])})
    if not found:
        return pd.Series(dtype=float)
    table = pd.DataFrame(found).sort_values(["end", "rank", "filed"],
                                            ascending=[True, True, False])
    best = table.groupby("end").first()["value"]
    best.index.name = "year_end"
    return best


def annual_table(facts: dict, years: int = FUNDAMENTAL_YEARS) -> pd.DataFrame:
    """Line items in $ millions and ratios, one row per fiscal year, newest last."""
    items = {label: annual_values(facts, tags, label in SEC_INSTANT) / MILLION
             for label, tags in SEC_TAGS.items()}
    table = pd.DataFrame(items).sort_index()
    if table.empty:
        return table
    table["net_margin"] = table["net_income"] / table["revenue"]
    table["return_on_equity"] = table["net_income"] / table["equity"]
    table["liabilities_to_assets"] = table["total_liabilities"] / table["total_assets"]
    table["cash_conversion"] = table["operating_cash_flow"] / table["net_income"]
    average_assets = table["total_assets"].rolling(2).mean()
    table["accruals_ratio"] = ((table["net_income"] - table["operating_cash_flow"])
                               / average_assets)
    table = table.dropna(subset=["revenue", "net_income"], how="all")
    table.insert(0, "fiscal_year", [f"FY{end.year}" for end in table.index])
    return table.tail(years)


def fundamentals_warnings(latest: dict, missing: list) -> list:
    """Earnings-quality flags and data gaps for the latest year."""
    found = []
    if missing:
        found.append({"level": "info", "code": "MISSING_ITEMS",
                      "message": "Some line items were not found in the filings: "
                                 + ", ".join(missing) + "."})
    accruals = latest.get("accruals_ratio")
    if accruals is not None and accruals > HIGH_ACCRUALS:
        found.append({"level": "caution", "code": "HIGH_ACCRUALS",
                      "message": "Accruals are high: earnings ran well ahead of "
                                 "operating cash flow relative to assets."})
    conversion = latest.get("cash_conversion")
    if conversion is not None and conversion < MIN_CASH_CONVERSION:
        found.append({"level": "caution", "code": "LOW_CASH_CONVERSION",
                      "message": "Operating cash flow fell short of net income in "
                                 "the latest year, so less of the profit arrived as "
                                 "cash."})
    equity = latest.get("equity")
    if equity is not None and equity < 0:
        found.append({"level": "caution", "code": "NEGATIVE_EQUITY",
                      "message": "Equity is negative, so return on equity is not "
                                 "meaningful."})
    return found


def analyze_fundamentals(facts: dict, ticker: str, data_info: dict | None = None):
    """The fundamentals analysis: (JSON-safe dict, table)."""
    table = annual_table(facts)
    if table.empty:
        raise FetchError(f"No annual 10-K figures were found for {ticker.upper()}.")
    latest = table.iloc[-1].to_dict()
    missing = [label for label in SEC_TAGS if pd.isna(latest.get(label))]
    rows = table.reset_index().assign(
        year_end=lambda frame: frame["year_end"].dt.strftime("%Y-%m-%d"))
    analysis = {
        "ticker": ticker.upper(), "company": facts.get("entityName", ticker.upper()),
        "data": data_info or {}, "years": rows.to_dict(orient="records"),
        "latest": {"fiscal_year": latest["fiscal_year"],
                   **{k: v for k, v in latest.items() if k != "fiscal_year"}},
        "thresholds": {"high_accruals": HIGH_ACCRUALS,
                       "min_cash_conversion": MIN_CASH_CONVERSION},
        "warnings": fundamentals_warnings(latest, missing),
    }
    return clean(analysis), table


def load_sample_facts(path: str) -> dict:
    """The fictional sample company, in the SEC's companyfacts format."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
