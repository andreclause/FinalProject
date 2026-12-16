"""Settings shared by the pipeline and the dashboard.

Kept in one place so nothing is hard-coded inside the functions.
"""

from pathlib import Path

# --- Where things live -------------------------------------------------------
CACHE_DIR = Path("cache")
RAW_DIR_NAME = "raw"  # downloaded SEC JSON goes in cache/raw/
OUTPUT_CSV = CACHE_DIR / "company_financials.csv"

# --- SEC endpoints -------------------------------------------------------------
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# SEC fair-access rule: at most 10 requests per second. Sleeping 0.2s between
# downloads keeps us well under it.
SECONDS_BETWEEN_REQUESTS = 0.2
REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3

# Re-download a cached file only when it is older than this.
CACHE_MAX_AGE_DAYS = 7

# --- Companies -------------------------------------------------------------------
# Well-known companies from different industries, so margins are easy to compare.
# Banks and insurers are left out on purpose: they don't report "revenue" or
# "operating income" the same way (see the gap analysis in the README).
DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "WMT", "KO", "NKE"]

# --- Which XBRL tags to read for each metric ---------------------------------
# Companies don't all use the same tag for the same idea, and tags changed over
# time (e.g. revenue rules changed in 2018, so "SalesRevenueNet" was replaced by
# "RevenueFromContractWithCustomerExcludingAssessedTax"). Each metric lists tags
# in priority order: for a given year, the first tag that has a value wins.
METRIC_TAGS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "shareholders_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
}

# A "full year" fact covers about 365 days. 52/53-week fiscal years (Apple, Nike)
# run 364 or 371 days, so allow some slack.
FULL_YEAR_MIN_DAYS = 350
FULL_YEAR_MAX_DAYS = 380

# Friendly names used by the dashboard.
METRIC_LABELS = {
    "revenue": "Revenue",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "operating_cash_flow": "Operating cash flow",
    "total_assets": "Total assets",
    "total_liabilities": "Total liabilities",
    "shareholders_equity": "Shareholders' equity",
    "net_margin": "Net margin",
    "operating_margin": "Operating margin",
    "revenue_growth": "Revenue growth (YoY)",
    "return_on_equity": "Return on equity",
    "liabilities_to_equity": "Liabilities-to-equity",
}

DOLLAR_METRICS = [
    "revenue",
    "net_income",
    "operating_income",
    "operating_cash_flow",
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
]
PERCENT_METRICS = ["net_margin", "operating_margin", "revenue_growth", "return_on_equity"]
RATIO_METRICS = ["liabilities_to_equity"]
