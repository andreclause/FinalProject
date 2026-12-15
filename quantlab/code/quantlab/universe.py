"""
universe.py — the same analysis for a small set of tickers, side by side.

A single ticker's result means little without a yardstick. Here every ticker in the
universe gets the same backtest, and the results are kept in LONG format, one row
per (ticker, metric, sample), because long tables group, filter and pivot easily:

    ticker  metric              value   sample
    SIM-A   sharpe_change       -0.11   test
"""

import pandas as pd

from .analyze import prepare, run_backtest
from .settings import PEER_METRICS


def prepare_universe(prices: pd.DataFrame) -> dict:
    """Fit the volatility model once per ticker (the slow part). Returns a dict of
    ticker -> prepared. Reuse it while only the sliders change."""
    return {ticker: prepare(prices[ticker]) for ticker in prices.columns}


def universe_table(prepared_map: dict, settings: dict) -> pd.DataFrame:
    """Results for every ticker as a long table: ticker, metric, value, sample.

    Built wide first (one row per ticker and sample) then melted, which is the
    shape the rest of the code filters and pivots.
    """
    rows = []
    for ticker, prepared in prepared_map.items():
        _, results = run_backtest(prepared, settings)
        for sample, result in results.items():
            rows.append({"ticker": ticker, "sample": sample, **result["change"]})
    wide = pd.DataFrame(rows)
    long = wide.melt(id_vars=["ticker", "sample"], value_vars=PEER_METRICS,
                     var_name="metric", value_name="value")
    return long[["ticker", "metric", "value", "sample"]]


def peer_summary(table: pd.DataFrame, ticker: str, sample: str = "test") -> dict | None:
    """Where `ticker` stands among the others on each peer metric.

    `percentile` is the share of the OTHER tickers it beats (higher is better for
    every metric). Returns None if the ticker is not in the table or has no peers.
    """
    part = table[(table["sample"] == sample) & table["value"].notna()]
    if ticker not in set(part["ticker"]):
        return None
    others = part[part["ticker"] != ticker]
    percentile = {}
    for metric in PEER_METRICS:
        mine = part[(part["ticker"] == ticker) & (part["metric"] == metric)]["value"]
        theirs = others[others["metric"] == metric]["value"]
        if mine.empty or theirs.empty:
            continue
        percentile[metric] = float((theirs < mine.iloc[0]).mean())
    if not percentile:
        return None
    return {"n": int(others["ticker"].nunique() + 1), "percentile": percentile}


def heatmap_matrix(table: pd.DataFrame, sample: str = "test") -> pd.DataFrame:
    """Tickers down, metrics across: the table the peer heatmap draws."""
    part = table[table["sample"] == sample]
    return part.pivot_table(index="ticker", columns="metric", values="value")[
        [m for m in PEER_METRICS if m in set(part["metric"])]]


def summary_by_metric(table: pd.DataFrame) -> pd.DataFrame:
    """Median result across the universe, per metric and sample (a groupby)."""
    return (table.groupby(["metric", "sample"])["value"].median()
            .unstack("sample").reset_index())
