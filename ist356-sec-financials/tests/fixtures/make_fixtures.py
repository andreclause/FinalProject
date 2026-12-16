"""Build small, made-up SEC files for the tests (run once; output is committed).

The numbers are invented, but the JSON has the same shape as the real
company_tickers.json and companyfacts files, including the messy parts the
pipeline has to handle:

SMPA (fiscal year ends late September, 52/53-week years)
  - revenue switches tags: "SalesRevenueNet" in 2019, the newer
    "RevenueFromContractWithCustomerExcludingAssessedTax" afterwards, and the
    2019 number appears under BOTH tags (the newer tag should win: 990, not 1000)
  - FY2021 revenue was restated: 1300 when first filed, 1310 in later 10-Ks
  - a 10-Q (quarterly) fact and a quarterly number inside a 10-K (both must be dropped)
  - balance-sheet dates with no revenue (2016, 2018) that must not become rows
  - FY2023 is a loss year
SMPB (calendar fiscal year)
  - uses the "Revenues" tag, never tags total liabilities (must be estimated)
  - FY2021 is missing entirely (growth for 2022 must be blank, not vs. 2020)
  - negative equity in FY2020
SMPC is in the ticker list but has no facts file (tests a per-company failure).

    python tests/fixtures/make_fixtures.py
"""

import json
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).parent / "raw"
M = 1_000_000  # values below are in millions


def year_end_dates(ends: dict[int, str]) -> dict[int, tuple[str | None, str]]:
    """{year: end} -> {year: (start, end)}, start = day after previous year-end."""
    periods = {}
    for year, end in ends.items():
        prev = ends.get(year - 1)
        if prev:
            start = (date.fromisoformat(prev) + timedelta(days=1)).isoformat()
        else:  # no previous year listed: assume a 52-week year
            start = (date.fromisoformat(end) - timedelta(days=363)).isoformat()
        periods[year] = (start, end)
    return periods


def ten_k_facts(values, periods, filing_years, cik, instant=False, overrides=None):
    """Facts as they appear across several 10-Ks.

    Each 10-K reports its own year plus comparison years: two prior years for
    income/cash-flow items, one prior year for balance-sheet items.
    """
    overrides = overrides or {}
    lookback = 1 if instant else 2
    facts = []
    for fy in filing_years:
        _, filing_end = periods[fy]
        filed = (date.fromisoformat(filing_end) + timedelta(days=35)).isoformat()
        accn = f"{cik:010d}-{str(fy)[2:]}-000100"
        for year in range(fy - lookback, fy + 1):
            if year not in values or year not in periods:
                continue
            start, end = periods[year]
            fact = {
                "end": end,
                "val": int(overrides.get((year, fy), values[year]) * M),
                "accn": accn,
                "fy": fy,
                "fp": "FY",
                "form": "10-K",
                "filed": filed,
            }
            if not instant:
                fact = {"start": start, **fact}
            facts.append(fact)
    return facts


def concept(facts, label):
    return {"label": label, "description": f"{label} (test data)", "units": {"USD": facts}}


def company_a():
    cik = 1111111
    periods = year_end_dates({
        2016: "2016-09-24", 2017: "2017-09-30", 2018: "2018-09-29", 2019: "2019-09-28",
        2020: "2020-09-26", 2021: "2021-09-25", 2022: "2022-09-24", 2023: "2023-09-30",
    })
    filings = [2019, 2020, 2021, 2022, 2023]

    new_revenue = ten_k_facts(
        {2019: 990, 2020: 1100, 2021: 1310, 2022: 1400, 2023: 1350},
        periods, [2020, 2021, 2022, 2023], cik, overrides={(2021, 2021): 1300},
    )
    # a quarterly 10-Q fact, and a quarterly number inside the FY2023 10-K
    new_revenue.append({"start": "2023-01-01", "end": "2023-04-01", "val": 330 * M,
                        "accn": "0001111111-23-000050", "fy": 2023, "fp": "Q2",
                        "form": "10-Q", "filed": "2023-05-05"})
    new_revenue.append({"start": "2023-07-02", "end": "2023-09-30", "val": 340 * M,
                        "accn": "0001111111-23-000100", "fy": 2023, "fp": "FY",
                        "form": "10-K", "filed": "2023-11-04"})

    usgaap = {
        "SalesRevenueNet": concept(ten_k_facts({2019: 1000}, periods, [2019], cik), "Sales Revenue, Net"),
        "RevenueFromContractWithCustomerExcludingAssessedTax": concept(new_revenue, "Revenue from contracts"),
        "NetIncomeLoss": concept(ten_k_facts(
            {2019: 100, 2020: 120, 2021: 160, 2022: 150, 2023: -20}, periods, filings, cik), "Net Income (Loss)"),
        "OperatingIncomeLoss": concept(ten_k_facts(
            {2019: 130, 2020: 150, 2021: 200, 2022: 190, 2023: 10}, periods, filings, cik), "Operating Income (Loss)"),
        "NetCashProvidedByUsedInOperatingActivities": concept(ten_k_facts(
            {2019: 140, 2020: 160, 2021: 210, 2022: 200, 2023: 60}, periods, filings, cik), "Operating cash flow"),
        "Assets": concept(ten_k_facts(
            {2018: 1900, 2019: 2000, 2020: 2100, 2021: 2300, 2022: 2400, 2023: 2500},
            periods, filings, cik, instant=True), "Assets"),
        "Liabilities": concept(ten_k_facts(
            {2018: 1150, 2019: 1200, 2020: 1250, 2021: 1300, 2022: 1350, 2023: 1500},
            periods, filings, cik, instant=True), "Liabilities"),
        "StockholdersEquity": concept(ten_k_facts(
            {2018: 750, 2019: 800, 2020: 850, 2021: 1000, 2022: 1050, 2023: 1000},
            periods, filings, cik, instant=True), "Stockholders' Equity"),
    }
    # equity statements also show older opening balances
    usgaap["StockholdersEquity"]["units"]["USD"].append(
        {"end": "2016-09-24", "val": 700 * M, "accn": "0001111111-19-000100",
         "fy": 2019, "fp": "FY", "form": "10-K", "filed": "2019-11-02"})

    dei = {"EntityCommonStockSharesOutstanding": {"label": "Shares outstanding", "units": {
        "shares": [{"end": "2023-10-20", "val": 5000000, "accn": "0001111111-23-000100",
                    "fy": 2023, "fp": "FY", "form": "10-K", "filed": "2023-11-04"}]}}}
    return {"cik": cik, "entityName": "SAMPLE COMPANY A", "facts": {"dei": dei, "us-gaap": usgaap}}


def company_b():
    cik = 2222222
    periods = year_end_dates({y: f"{y}-12-31" for y in (2018, 2019, 2020, 2022, 2023)})
    periods[2022] = ("2022-01-01", "2022-12-31")  # 2021 is missing, so set 2022's start by hand
    filings = [2019, 2020, 2022, 2023]
    usgaap = {
        "Revenues": concept(ten_k_facts({2019: 500, 2020: 450, 2022: 600, 2023: 690}, periods, filings, cik), "Revenues"),
        "NetIncomeLoss": concept(ten_k_facts({2019: 50, 2020: 30, 2022: 90, 2023: 120}, periods, filings, cik), "Net Income (Loss)"),
        "OperatingIncomeLoss": concept(ten_k_facts({2019: 70, 2020: 45, 2022: 110, 2023: 150}, periods, filings, cik), "Operating Income (Loss)"),
        "Assets": concept(ten_k_facts({2019: 1000, 2020: 1100, 2022: 1200, 2023: 1300}, periods, filings, cik, instant=True), "Assets"),
        "StockholdersEquity": concept(ten_k_facts({2019: 400, 2020: -50, 2022: 300, 2023: 350}, periods, filings, cik, instant=True), "Stockholders' Equity"),
    }
    return {"cik": cik, "entityName": "Sample Company B, Inc.", "facts": {"us-gaap": usgaap}}


def ticker_table():
    return {
        "0": {"cik_str": 1111111, "ticker": "SMPA", "title": "SAMPLE COMPANY A"},
        "1": {"cik_str": 2222222, "ticker": "SMPB", "title": "Sample Company B, Inc."},
        "2": {"cik_str": 3333333, "ticker": "SMPC", "title": "SAMPLE COMPANY C"},
        "3": {"cik_str": 4444444, "ticker": "BRK-B", "title": "SAMPLE HOLDINGS"},
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "company_tickers.json": ticker_table(),
        "companyfacts_CIK0001111111.json": company_a(),
        "companyfacts_CIK0002222222.json": company_b(),
    }
    for name, data in files.items():
        with open(OUT / name, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print("wrote", OUT / name)
