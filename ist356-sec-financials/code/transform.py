"""Transform step: turn raw SEC JSON into one tidy table of yearly financials.

Raw companyfacts JSON is nested like this:

    facts -> "us-gaap" -> tag (e.g. "NetIncomeLoss") -> "units" -> "USD" -> [fact, fact, ...]

and each fact is a dict such as
    {"start": "2022-09-25", "end": "2023-09-30", "val": 96995000000,
     "fy": 2023, "fp": "FY", "form": "10-K", "filed": "2023-11-03", ...}

The steps below go from that to one row per company per fiscal year:

    extract_facts       nested JSON  -> long table (one row per reported number)
    select_annual_facts long table   -> only full-year 10-K numbers, one per metric per year
    pivot_metrics       long -> wide  (one column per metric)
    add_ratios          margins, growth, return on equity, leverage
"""

import pandas as pd

import config

# ---------------------------------------------------------------------------
# Tickers -> CIKs
# ---------------------------------------------------------------------------


def normalize_ticker(ticker: str) -> str:
    """Clean up a ticker typed by a person: ' brk.b ' -> 'BRK-B' (the SEC's spelling)."""
    return ticker.strip().upper().replace(".", "-")


def tidy_company_name(name: str) -> str:
    """SEC names are often ALL CAPS ('MICROSOFT CORP'); make those readable."""
    return name.title() if name.isupper() else name


def ticker_table_to_frame(raw: dict) -> pd.DataFrame:
    """SEC company_tickers.json -> DataFrame with columns ticker, cik, company.

    The raw file is a dict of dicts keyed "0", "1", ...: {"0": {"cik_str": 320193,
    "ticker": "AAPL", "title": "Apple Inc."}, ...}
    """
    df = pd.DataFrame.from_dict(raw, orient="index")
    df = df.rename(columns={"cik_str": "cik", "title": "company"})
    df["ticker"] = df["ticker"].str.upper()
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    df["company"] = df["company"].apply(lambda name: tidy_company_name(str(name)))
    # a few companies list the same ticker twice; keep the first
    return df.drop_duplicates("ticker")[["ticker", "cik", "company"]].reset_index(drop=True)


def resolve_tickers(tickers: list[str], ticker_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Look up the CIK for each requested ticker.

    Returns (found, missing): found has ticker, cik, company for every ticker the
    SEC knows; missing lists the ones it doesn't (typos, delisted companies...).
    """
    requested = pd.DataFrame({"ticker": [normalize_ticker(t) for t in tickers]}).drop_duplicates()
    merged = requested.merge(ticker_df, on="ticker", how="left", indicator=True)
    missing = merged.loc[merged["_merge"] == "left_only", "ticker"].tolist()
    found = merged.loc[merged["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)
    return found, missing


# ---------------------------------------------------------------------------
# Nested JSON -> long table
# ---------------------------------------------------------------------------

FACT_COLUMNS = ["ticker", "metric", "tag", "priority", "start", "end", "val", "fy", "fp", "form", "filed"]


def extract_facts(companyfacts: dict, ticker: str, metric_tags: dict = config.METRIC_TAGS) -> pd.DataFrame:
    """Pull every USD fact for the tags we care about into one long DataFrame.

    "priority" records where the tag sits in its metric's list (0 = preferred),
    so later we can pick the best tag when a company reports several.
    """
    usgaap = companyfacts.get("facts", {}).get("us-gaap", {})
    frames = []
    for metric, tags in metric_tags.items():
        for priority, tag in enumerate(tags):
            facts = usgaap.get(tag, {}).get("units", {}).get("USD", [])
            if not facts:
                continue
            frame = pd.DataFrame(facts).assign(ticker=ticker, metric=metric, tag=tag, priority=priority)
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=FACT_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    if "start" not in df.columns:  # only balance-sheet (instant) facts were found
        df["start"] = None
    return df.reindex(columns=FACT_COLUMNS)


# ---------------------------------------------------------------------------
# Long table -> one number per company / metric / year
# ---------------------------------------------------------------------------


def select_annual_facts(facts: pd.DataFrame) -> pd.DataFrame:
    """Keep one full-year 10-K number per ticker, metric and period end date.

    Why each filter is needed:
    - form/fp: 10-Qs are quarterly; we want annual reports (10-K, or 10-K/A amendments)
    - period length: a 10-K also contains some quarterly numbers, so a flow metric
      (revenue, income, cash flow) must cover ~1 year. Balance-sheet metrics are
      "instant" facts with no start date, so they pass.
    - duplicates: each year appears in three 10-Ks (as the current year and then as
      a comparison year), and some years appear under two tags. Keep the preferred
      tag, and within that the most recently filed value (it includes restatements).
    """
    df = facts[facts["form"].isin(["10-K", "10-K/A"]) & (facts["fp"] == "FY")].copy()

    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df = df.dropna(subset=["end", "val"])

    period_days = (df["end"] - df["start"]).dt.days
    is_instant = df["start"].isna()
    is_full_year = period_days.between(config.FULL_YEAR_MIN_DAYS, config.FULL_YEAR_MAX_DAYS)
    df = df[is_instant | is_full_year]

    df = df.sort_values(["priority", "filed"], ascending=[True, False])
    df = df.drop_duplicates(subset=["ticker", "metric", "end"], keep="first")
    return df.sort_values(["ticker", "metric", "end"]).reset_index(drop=True)


def fiscal_year_from_end(end: pd.Series) -> pd.Series:
    """Label a fiscal year by the calendar year it ends in.

    52/53-week years sometimes end a few days into January (e.g. 2022-01-01),
    which really belongs to the previous year, so step back one week first.
    """
    return (end - pd.Timedelta(days=7)).dt.year


def pivot_metrics(annual: pd.DataFrame) -> pd.DataFrame:
    """Long (one row per metric) -> wide (one row per company-year, one column per metric).

    Flow and balance-sheet numbers for the same fiscal year share the same end
    date, so pivoting on (ticker, end) lines them up in one row.
    """
    wide = annual.pivot(index=["ticker", "end"], columns="metric", values="val").reset_index()
    wide.columns.name = None

    for metric in config.METRIC_TAGS:  # make sure every metric column exists
        if metric not in wide.columns:
            wide[metric] = float("nan")
    wide[list(config.METRIC_TAGS)] = wide[list(config.METRIC_TAGS)].astype("float64")

    # a fiscal-year row is only useful if it has revenue (balance-sheet dates from
    # older equity statements otherwise create half-empty rows)
    wide = wide.dropna(subset=["revenue"])

    wide = wide.rename(columns={"end": "period_end"})
    wide["fiscal_year"] = fiscal_year_from_end(wide["period_end"])
    # if a company changed its year-end, two periods can land on one label: keep the later
    wide = wide.sort_values("period_end").drop_duplicates(["ticker", "fiscal_year"], keep="last")
    return wide.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------


def add_ratios(wide: pd.DataFrame) -> pd.DataFrame:
    """Add the comparison ratios. All are vectorized column math except revenue growth,
    which needs the previous year *of the same company* (groupby + shift)."""
    df = wide.sort_values(["ticker", "fiscal_year"]).copy()

    # Some companies never tag total liabilities. Assets = Liabilities + Equity,
    # so fill the gap from the other two and flag that we did.
    estimated = df["total_liabilities"].isna() & df["total_assets"].notna() & df["shareholders_equity"].notna()
    df.loc[estimated, "total_liabilities"] = df["total_assets"] - df["shareholders_equity"]
    df["liabilities_estimated"] = estimated

    df["net_margin"] = df["net_income"] / df["revenue"]
    df["operating_margin"] = df["operating_income"] / df["revenue"]

    # Negative equity (common after big buybacks) makes these ratios meaningless.
    positive_equity = df["shareholders_equity"] > 0
    df["return_on_equity"] = (df["net_income"] / df["shareholders_equity"]).where(positive_equity)
    df["liabilities_to_equity"] = (df["total_liabilities"] / df["shareholders_equity"]).where(positive_equity)

    # Growth only counts if last row really is last year (no gap in the data).
    previous_revenue = df.groupby("ticker")["revenue"].shift(1)
    previous_year = df.groupby("ticker")["fiscal_year"].shift(1)
    consecutive = (previous_year == df["fiscal_year"] - 1) & (previous_revenue > 0)
    df["revenue_growth"] = (df["revenue"] / previous_revenue - 1).where(consecutive)

    df["health_summary"] = df.apply(health_summary, axis=1)
    return df.reset_index(drop=True)


def health_summary(row: pd.Series) -> str:
    """Plain-English summary of one company-year, for readers new to financials.

    Uses rule-of-thumb thresholds (not investment advice). Written as a row
    function for df.apply(axis=1) because it combines several columns with if/else.
    """
    notes = []

    margin = row.get("net_margin")
    if pd.isna(margin):
        notes.append("no profit data")
    elif margin < 0:
        notes.append("losing money")
    elif margin >= 0.15:
        notes.append("high margin")
    else:
        notes.append("profitable")

    growth = row.get("revenue_growth")
    if pd.notna(growth):
        notes.append("growing" if growth > 0 else "shrinking")

    equity = row.get("shareholders_equity")
    leverage = row.get("liabilities_to_equity")
    if pd.notna(equity) and equity <= 0:
        notes.append("negative equity")
    elif pd.notna(leverage) and leverage > 3:
        notes.append("heavily leveraged")

    return ", ".join(notes)


# ---------------------------------------------------------------------------
# Whole transform + helpers for the dashboard
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS = (
    ["ticker", "company", "cik", "fiscal_year", "period_end"]
    + list(config.METRIC_TAGS)
    + ["liabilities_estimated", "net_margin", "operating_margin", "revenue_growth",
       "return_on_equity", "liabilities_to_equity", "health_summary"]
)


def build_financials(facts_by_ticker: dict[str, dict], companies: pd.DataFrame) -> pd.DataFrame:
    """Run every transform step for all companies and return the final table.

    facts_by_ticker: {"AAPL": <companyfacts JSON>, ...}
    companies:       DataFrame with ticker, cik, company (from resolve_tickers)
    """
    long = pd.concat(
        [extract_facts(facts, ticker) for ticker, facts in facts_by_ticker.items()],
        ignore_index=True,
    )
    annual = select_annual_facts(long)
    if annual.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    financials = add_ratios(pivot_metrics(annual))
    financials = financials.merge(companies[["ticker", "cik", "company"]], on="ticker", how="left")
    return financials[OUTPUT_COLUMNS]


def latest_snapshot(financials: pd.DataFrame) -> pd.DataFrame:
    """Most recent fiscal year for each company."""
    latest_idx = financials.groupby("ticker")["fiscal_year"].idxmax()
    return financials.loc[latest_idx].reset_index(drop=True)


def to_long(df: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    """Wide -> long so several ratios can be drawn side by side in one grouped bar chart."""
    return df.melt(
        id_vars=["ticker", "fiscal_year"],
        value_vars=value_columns,
        var_name="metric",
        value_name="value",
    )
