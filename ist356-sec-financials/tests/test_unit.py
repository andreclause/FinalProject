"""Unit tests for the transform step, using small made-up data in the SEC's shape.

tests/fixtures/raw/ holds invented company files (see make_fixtures.py for the
tricky cases each one contains). Expected values can be checked by hand.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import transform

RAW = Path("tests/fixtures/raw")


def load(name):
    with open(RAW / name, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def ticker_df():
    return transform.ticker_table_to_frame(load("company_tickers.json"))


@pytest.fixture
def financials(ticker_df):
    companies, _ = transform.resolve_tickers(["SMPA", "SMPB"], ticker_df)
    facts = {
        "SMPA": load("companyfacts_CIK0001111111.json"),
        "SMPB": load("companyfacts_CIK0002222222.json"),
    }
    return transform.build_financials(facts, companies)


def row(df, ticker, year):
    match = df[(df["ticker"] == ticker) & (df["fiscal_year"] == year)]
    assert len(match) == 1, f"expected one row for {ticker} {year}, got {len(match)}"
    return match.iloc[0]


# --- tickers -------------------------------------------------------------------

def test_normalize_ticker():
    assert transform.normalize_ticker(" aapl ") == "AAPL"
    assert transform.normalize_ticker("brk.b") == "BRK-B"


def test_tidy_company_name():
    assert transform.tidy_company_name("MICROSOFT CORP") == "Microsoft Corp"
    assert transform.tidy_company_name("Apple Inc.") == "Apple Inc."


def test_ticker_table_pads_cik(ticker_df):
    assert ticker_df.loc[ticker_df["ticker"] == "SMPA", "cik"].item() == "0001111111"


def test_resolve_tickers_reports_unknown(ticker_df):
    found, missing = transform.resolve_tickers(["smpa", "brk.b", "NOPE", "SMPA"], ticker_df)
    assert found["ticker"].tolist() == ["SMPA", "BRK-B"]  # cleaned, de-duplicated
    assert missing == ["NOPE"]


# --- extracting and filtering facts -------------------------------------------

def test_extract_facts_ignores_other_taxonomies_and_tags():
    facts = transform.extract_facts(load("companyfacts_CIK0001111111.json"), "SMPA")
    assert set(facts["metric"]) <= set(transform.config.METRIC_TAGS)
    assert "EntityCommonStockSharesOutstanding" not in set(facts["tag"])


def test_extract_facts_with_no_matching_tags():
    facts = transform.extract_facts({"facts": {"us-gaap": {}}}, "XYZ")
    assert facts.empty
    assert list(facts.columns) == transform.FACT_COLUMNS


def test_select_annual_drops_quarterly_numbers():
    facts = transform.extract_facts(load("companyfacts_CIK0001111111.json"), "SMPA")
    annual = transform.select_annual_facts(facts)
    revenue = annual[annual["metric"] == "revenue"]
    assert 330e6 not in revenue["val"].tolist()  # 10-Q quarter
    assert 340e6 not in revenue["val"].tolist()  # quarter inside the 10-K
    assert revenue["end"].is_unique


def test_preferred_tag_wins(financials):
    # 2019 revenue is reported as SalesRevenueNet=1000 and under the newer tag=990
    assert row(financials, "SMPA", 2019)["revenue"] == 990e6


def test_latest_filing_wins_for_restated_numbers(financials):
    # FY2021 revenue was first filed as 1300, later restated to 1310
    assert row(financials, "SMPA", 2021)["revenue"] == 1310e6


def test_balance_sheet_dates_without_revenue_are_dropped(financials):
    smpa_years = financials.loc[financials["ticker"] == "SMPA", "fiscal_year"].tolist()
    assert smpa_years == [2019, 2020, 2021, 2022, 2023]


def test_fiscal_year_from_end_handles_early_january():
    ends = pd.to_datetime(pd.Series(["2022-01-01", "2022-12-31", "2023-09-30", "2024-01-31"]))
    assert transform.fiscal_year_from_end(ends).tolist() == [2021, 2022, 2023, 2024]


# --- ratios ---------------------------------------------------------------------

def test_margins(financials):
    r = row(financials, "SMPB", 2023)
    assert r["net_margin"] == pytest.approx(120 / 690)
    assert r["operating_margin"] == pytest.approx(150 / 690)


def test_revenue_growth(financials):
    assert row(financials, "SMPA", 2020)["revenue_growth"] == pytest.approx(1100 / 990 - 1)
    assert pd.isna(row(financials, "SMPA", 2019)["revenue_growth"])  # no earlier year


def test_revenue_growth_blank_when_a_year_is_missing(financials):
    # SMPB has no FY2021, so 2022 must not be compared with 2020
    assert pd.isna(row(financials, "SMPB", 2022)["revenue_growth"])


def test_missing_liabilities_are_estimated(financials):
    r = row(financials, "SMPB", 2023)
    assert r["liabilities_estimated"]
    assert r["total_liabilities"] == 1300e6 - 350e6
    assert not row(financials, "SMPA", 2023)["liabilities_estimated"]


def test_negative_equity_blanks_equity_ratios(financials):
    r = row(financials, "SMPB", 2020)
    assert pd.isna(r["return_on_equity"])
    assert pd.isna(r["liabilities_to_equity"])


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"net_margin": -0.05, "revenue_growth": -0.1}, "losing money, shrinking"),
        ({"net_margin": 0.20, "revenue_growth": 0.3}, "high margin, growing"),
        ({"net_margin": 0.05, "shareholders_equity": -10.0}, "profitable, negative equity"),
        ({"net_margin": 0.05, "shareholders_equity": 10.0, "liabilities_to_equity": 4.0},
         "profitable, heavily leveraged"),
        ({}, "no profit data"),
    ],
)
def test_health_summary(values, expected):
    assert transform.health_summary(pd.Series(values, dtype="float64")) == expected


# --- dashboard helpers ------------------------------------------------------------

def test_latest_snapshot(financials):
    latest = transform.latest_snapshot(financials)
    assert dict(zip(latest["ticker"], latest["fiscal_year"])) == {"SMPA": 2023, "SMPB": 2023}


def test_to_long(financials):
    latest = transform.latest_snapshot(financials)
    long = transform.to_long(latest, ["net_margin", "operating_margin"])
    assert len(long) == 2 * 2
    assert set(long.columns) == {"ticker", "fiscal_year", "metric", "value"}
