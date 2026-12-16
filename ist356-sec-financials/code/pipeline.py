"""Run the whole pipeline: acquire -> transform -> save.

    python code/pipeline.py                      # default companies (config.DEFAULT_TICKERS)
    python code/pipeline.py AAPL MSFT COST       # pick your own tickers
    python code/pipeline.py --refresh            # ignore the cache and re-download
    python code/pipeline.py --offline            # never call the SEC; use cache/raw only

Output: cache/company_financials.csv (one row per company per fiscal year),
which the dashboard reads:  streamlit run code/dashboard.py
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

import config
import sec_client
import transform

log = logging.getLogger("pipeline")


class PipelineError(Exception):
    """The pipeline could not produce any output."""


def run_pipeline(
    tickers: list[str],
    cache_dir: Path = config.CACHE_DIR,
    output_csv: Path = config.OUTPUT_CSV,
    max_age_days: float = config.CACHE_MAX_AGE_DAYS,
    offline: bool = False,
) -> pd.DataFrame:
    """Download (or reuse) SEC data for tickers, build the financials table, save it as CSV."""
    raw_dir = Path(cache_dir) / config.RAW_DIR_NAME
    user_agent = None if offline else sec_client.get_user_agent()
    fetch_options = {"user_agent": user_agent, "max_age_days": max_age_days, "offline": offline}

    # 1. Acquire: tickers -> CIKs
    ticker_df = transform.ticker_table_to_frame(sec_client.fetch_ticker_table(raw_dir, **fetch_options))
    companies, missing = transform.resolve_tickers(tickers, ticker_df)
    if missing:
        log.warning("Skipping tickers the SEC doesn't know: %s", ", ".join(missing))

    # 2. Acquire: company facts, one company at a time; one failure doesn't stop the rest
    facts_by_ticker = {}
    for company in companies.itertuples():
        try:
            facts_by_ticker[company.ticker] = sec_client.fetch_company_facts(company.cik, raw_dir, **fetch_options)
        except sec_client.SecApiError as e:
            log.warning("Skipping %s: %s", company.ticker, e)

    if not facts_by_ticker:
        raise PipelineError("No company data could be loaded, so there is nothing to save.")

    # 3. Transform
    financials = transform.build_financials(facts_by_ticker, companies)
    if financials.empty:
        raise PipelineError("Data was downloaded but no full-year 10-K numbers were found.")

    no_rows = sorted(set(facts_by_ticker) - set(financials["ticker"]))
    if no_rows:
        log.warning("No usable yearly numbers for: %s", ", ".join(no_rows))

    # 4. Save
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    financials.to_csv(output_csv, index=False)
    log.info(
        "Saved %d rows (%d companies, fiscal years %d-%d) to %s",
        len(financials),
        financials["ticker"].nunique(),
        financials["fiscal_year"].min(),
        financials["fiscal_year"].max(),
        output_csv,
    )
    return financials


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a yearly financials table from SEC filings.")
    parser.add_argument("tickers", nargs="*", default=config.DEFAULT_TICKERS,
                        help="stock tickers (default: %(default)s)")
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    parser.add_argument("--output", type=Path, default=config.OUTPUT_CSV)
    parser.add_argument("--refresh", action="store_true", help="re-download even if the cache is fresh")
    parser.add_argument("--offline", action="store_true", help="use cached files only, never call the SEC")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
    args = parse_args(argv)
    try:
        financials = run_pipeline(
            tickers=args.tickers,
            cache_dir=args.cache_dir,
            output_csv=args.output,
            max_age_days=0 if args.refresh else config.CACHE_MAX_AGE_DAYS,
            offline=args.offline,
        )
    except (sec_client.SecApiError, PipelineError) as e:
        log.error("%s", e)
        return 1

    latest = transform.latest_snapshot(financials)
    print("\nLatest fiscal year per company:")
    print(
        latest[["ticker", "fiscal_year", "revenue", "net_margin", "revenue_growth", "health_summary"]]
        .assign(revenue=lambda d: d["revenue"] / 1e9)
        .rename(columns={"revenue": "revenue_$B"})
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
