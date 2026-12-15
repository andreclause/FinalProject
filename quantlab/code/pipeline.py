"""
pipeline.py — from a data source to everything the dashboard needs.

    build(source)          load the universe and fit the volatility model per ticker
    load_ticker(...)       one ticker's prices and where they came from
    analyze_for(...)       the volatility-targeting analysis for one ticker
    options_for(...)       option prices from that ticker's volatility forecast
    pairs_for(...)         the pairs-trading analysis for two tickers
    fundamentals_for(...)  line items and ratios from SEC filings
    save_outputs(...)      write every result to data/output/ (JSON and CSV)

`run` is `build` with Streamlit's cache around it when Streamlit is installed, so
the slow fit happens once per source, not on every click.

    python code/pipeline.py          sample data: print headlines, save outputs
    python code/pipeline.py live     the same for saved live prices
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from quantlab import (
    analyze_ticker,
    fetch_prices,
    load_sample_prices,
    peer_summary,
    prepare,
    prepare_universe,
    run_backtest,
    universe_table,
)
from quantlab.analyze import clean
from quantlab.extract import fetch_universe, fetched_on, saved_tickers
from quantlab.fundamentals import (
    analyze_fundamentals,
    fetch_company_facts,
    load_sample_facts,
)
from quantlab.garch import term_vol
from quantlab.guards import fit_ok
from quantlab.options import option_analysis, simulate_gbm
from quantlab.pairs import analyze_pair
from quantlab.settings import (
    CALENDAR_DAYS,
    DEFAULT_SETTINGS,
    LIVE_UNIVERSE,
    MC_PATHS,
    OUTPUT_DIR,
    OPTION_DAYS,
    PAIR_ENTRY_Z,
    PAIR_EXIT_Z,
    PROVIDER,
    RISK_FREE_RATE,
    SAMPLE_PAIRS,
    SAMPLE_PAIRS_FILE,
    SAMPLE_SEC_FILE,
    STRIKE_PCT,
    TRADING_DAYS,
)
from quantlab.universe import heatmap_matrix

SAMPLE = "sample"
LIVE = "live"
MIN_LIVE_PEERS = 4


def sample_info() -> dict:
    """Data-source facts for the simulated sample."""
    return {"source": SAMPLE, "provider": "simulated", "simulated": True,
            "cached": False, "fetched": None}


def live_info(ticker: str, was_saved: bool) -> dict:
    """Data-source facts for a live ticker."""
    return {"source": LIVE, "provider": PROVIDER, "simulated": False,
            "cached": was_saved, "fetched": fetched_on(ticker)}


def build(source: str) -> dict:
    """Load the universe for `source` and fit each ticker. Live mode uses only
    LIVE_UNIVERSE tickers already saved on disk, so building never spends a request.
    """
    if source == SAMPLE:
        prices = load_sample_prices()
    else:
        saved = saved_tickers(LIVE_UNIVERSE)
        prices = fetch_universe(saved) if len(saved) >= MIN_LIVE_PEERS else None
    prepared_map = prepare_universe(prices) if prices is not None else {}
    return {"source": source, "prices": prices, "prepared_map": prepared_map}


try:
    import streamlit as st

    run = st.cache_data(show_spinner=False)(build)
except ImportError:  # the pipeline works without Streamlit installed
    run = build


def load_ticker(bundle: dict, ticker: str) -> tuple:
    """Prices for `ticker` and the facts about where they came from. In live mode a
    ticker that is not saved is fetched (one request); errors are FetchError."""
    if bundle["source"] == SAMPLE:
        return bundle["prices"][ticker], sample_info()
    was_saved = ticker.upper() in {t.upper() for t in saved_tickers([ticker.upper()])}
    prices = fetch_prices(ticker.upper())
    return prices, live_info(ticker.upper(), was_saved)


def analyze_for(bundle: dict, ticker: str, settings: dict | None = None,
                trials: int = 1) -> dict:
    """Everything for one ticker: {"analysis", "frame", "prepared", "matrix"}.

    `matrix` is the peer table for the heatmap (None when there are no peers).
    """
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    prices, info = load_ticker(bundle, ticker)
    prepared = bundle["prepared_map"].get(ticker) or prepare(prices)
    table = peers = None
    if bundle["prepared_map"]:
        pool = dict(bundle["prepared_map"])
        pool.setdefault(ticker, prepared)
        table = universe_table(pool, settings)
        peers = peer_summary(table, ticker)
    analysis = analyze_ticker(prices, ticker, settings, info, prepared, peers, trials)
    frame, _ = run_backtest(prepared, settings)
    return {"analysis": analysis, "frame": frame, "prepared": prepared,
            "table": table}


def options_for(parts: dict, strike_pct: float = STRIKE_PCT,
                days: int = OPTION_DAYS, kind: str = "call",
                n_paths: int = MC_PATHS, rate: float = RISK_FREE_RATE) -> dict:
    """Option prices from the ticker's own volatility forecast.

    `parts` is what analyze_for returned. Returns {"analysis", "paths"} where paths
    is a small set of simulated price paths for the chart.
    """
    prepared = parts["prepared"]
    params = prepared["params"]
    trading_days = max(round(days * TRADING_DAYS / CALENDAR_DAYS), 1)
    next_day = float(prepared["forecast"].iloc[-1])
    garch_vol = term_vol(next_day, params, trading_days)
    realized = float(prepared["returns"].tail(TRADING_DAYS).std()
                     * np.sqrt(TRADING_DAYS))
    spot = float(prepared["prices"].iloc[-1])
    analysis = clean(option_analysis(
        parts["analysis"]["ticker"], spot, garch_vol, realized, strike_pct, days,
        kind, n_paths, rate, fit_ok(params)))
    paths = simulate_gbm(spot, rate, analysis["sigma"], days / CALENDAR_DAYS,
                         trading_days, 60, seed=1)
    return {"analysis": analysis, "paths": paths}


def load_pair_prices(source: str, first: str, second: str) -> tuple:
    """Prices for two tickers and where they came from."""
    if source == SAMPLE:
        prices = pd.read_csv(SAMPLE_PAIRS_FILE, index_col="date", parse_dates=True)
        return prices[first], prices[second], sample_info()
    one, two = fetch_prices(first.upper()), fetch_prices(second.upper())
    return one, two, live_info(first.upper(), True)


def pairs_for(source: str, first: str, second: str,
              cost_bps: float = DEFAULT_SETTINGS["cost_bps"],
              entry: float = PAIR_ENTRY_Z, exit_z: float = PAIR_EXIT_Z) -> dict:
    """The pairs analysis: {"analysis", "frame"}."""
    one, two, info = load_pair_prices(source, first, second)
    analysis, frame = analyze_pair(one, two, first.upper(), second.upper(), cost_bps,
                                   entry, exit_z, info)
    return {"analysis": analysis, "frame": frame}


def fundamentals_for(source: str, ticker: str) -> dict:
    """SEC fundamentals: {"analysis", "table"}. The sample is a fictional company."""
    if source == SAMPLE:
        facts = load_sample_facts(SAMPLE_SEC_FILE)
        info = {"source": SAMPLE, "provider": "fictional sample", "simulated": True}
        label = "EXAMPLE"
    else:
        facts = fetch_company_facts(ticker)
        info = {"source": LIVE, "provider": "SEC EDGAR", "simulated": False}
        label = ticker
    analysis, table = analyze_fundamentals(facts, label, info)
    return {"analysis": analysis, "table": table}


def _write_json(path: str, value) -> None:
    """Save one JSON file."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1)


def save_outputs(bundle: dict, settings: dict | None = None) -> list:
    """Write every result for `bundle`'s source to data/output/<source>/.

    analysis_<TICKER>.json   the full analysis for each ticker
    headlines.csv            one row per ticker: verdict and unseen-window numbers
    universe_results.csv     the long peer table (ticker, metric, value, sample)
    peer_heatmap.csv         the same, pivoted for the heatmap
    pairs_<A>_<B>.json       each sample pair (sample source only)
    fundamentals.json        the fundamentals sample (sample source only)

    Returns the paths written.
    """
    folder = os.path.join(OUTPUT_DIR, bundle["source"])
    os.makedirs(folder, exist_ok=True)
    written, rows, table = [], [], None
    for ticker in bundle["prepared_map"]:
        parts = analyze_for(bundle, ticker, settings)
        analysis, table = parts["analysis"], parts["table"]
        path = os.path.join(folder, f"analysis_{ticker}.json")
        _write_json(path, analysis)
        written.append(path)
        test = analysis["results"]["test"]
        rows.append({"ticker": ticker, "headline": analysis["headline"],
                     "sharpe_strategy": test["strategy"]["sharpe"],
                     "sharpe_buy_hold": test["buy_hold"]["sharpe"],
                     **test["change"], "warnings": len(analysis["warnings"])})
    if rows:
        frames = {"headlines.csv": pd.DataFrame(rows),
                  "universe_results.csv": table,
                  "peer_heatmap.csv": heatmap_matrix(table).reset_index()}
        for name, frame in frames.items():
            frame.to_csv(os.path.join(folder, name), index=False)
            written.append(os.path.join(folder, name))
    if bundle["source"] == SAMPLE:
        for first, second in SAMPLE_PAIRS.values():
            path = os.path.join(folder, f"pairs_{first}_{second}.json")
            _write_json(path, pairs_for(SAMPLE, first, second)["analysis"])
            written.append(path)
        path = os.path.join(folder, "fundamentals.json")
        _write_json(path, fundamentals_for(SAMPLE, "EXAMPLE")["analysis"])
        written.append(path)
    return written


def saved_headlines(source: str):
    """The saved headlines table for `source`, or None if not saved yet."""
    path = os.path.join(OUTPUT_DIR, source, "headlines.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def main(source: str = SAMPLE) -> None:
    """Print the headline for every ticker in `source` and save all outputs."""
    bundle = build(source)
    if not bundle["prepared_map"]:
        print("No saved live prices yet: run python code/fetch_live.py first.")
        return
    written = save_outputs(bundle)
    print(saved_headlines(source).round(3).to_string(index=False))
    print(f"\nSaved {len(written)} files to {os.path.join(OUTPUT_DIR, source)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else SAMPLE)
