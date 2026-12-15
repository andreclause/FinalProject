"""
charts.py — every figure the app shows. Each function returns a figure and draws
nothing to the screen; the dashboard decides where it goes.

Matplotlib figures should be released with `close(fig)` after they are shown.
Plotly is imported inside its function so the rest of the package works without it.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .settings import TRADING_DAYS

STRATEGY = "#D44500"    # Syracuse orange
HOLD = "#000E54"        # Syracuse blue
GREY = "#6B7280"


def close(fig) -> None:
    """Release a matplotlib figure's memory."""
    plt.close(fig)


def make_equity_chart(frame: pd.DataFrame, returns: pd.Series):
    """Growth of 1: the strategy (after costs) against buy-and-hold, with the unseen
    window shaded. Returns a Plotly figure."""
    import plotly.express as px

    hold = (1.0 + returns).cumprod()
    data = pd.DataFrame({"Volatility targeting (after costs)": frame["equity_net"],
                         "Buy and hold": hold.reindex(frame.index)})
    data.index.name = "date"
    fig = px.line(data, labels={"value": "Growth of 1", "variable": ""},
                  color_discrete_sequence=[STRATEGY, HOLD])
    test = frame.index[frame["sample"] == "test"]
    fig.add_vrect(x0=test[0].strftime("%Y-%m-%d"), x1=test[-1].strftime("%Y-%m-%d"),
                  fillcolor=GREY, opacity=0.12, line_width=0)
    fig.update_layout(legend={"orientation": "h", "y": 1.1}, margin={"t": 30})
    return fig


def make_exposure_chart(frame: pd.DataFrame):
    """How much of the asset the strategy held each day (1.0 is fully invested)."""
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(frame.index, frame["position"], color=STRATEGY, linewidth=1)
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.8)
    test = frame.index[frame["sample"] == "test"]
    ax.axvspan(test[0], test[-1], color=GREY, alpha=0.12, label="unseen window")
    ax.set_ylabel("Position held")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_vol_chart(prepared: dict, window: int = 63):
    """The model's volatility forecast against the volatility that followed."""
    root = np.sqrt(TRADING_DAYS)
    forecast = prepared["forecast"] * root
    realized = prepared["returns"].rolling(window).std().shift(-window) * root
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(forecast.index, forecast, color=STRATEGY, linewidth=1, label="Forecast")
    ax.plot(realized.index, realized, color=HOLD, linewidth=1,
            label=f"Realized over the next {window} days")
    ax.set_ylabel("Annualized volatility")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_peer_heatmap(matrix: pd.DataFrame, highlight: str | None = None):
    """Tickers by metric on the unseen window, coloured around zero (green is
    better). `highlight` outlines one ticker's row."""
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(matrix) + 1.5))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax,
                cbar=False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if highlight in matrix.index:
        row = list(matrix.index).index(highlight)
        ax.add_patch(plt.Rectangle((0, row), matrix.shape[1], 1, fill=False,
                                   edgecolor="black", linewidth=2))
    fig.tight_layout()
    return fig


def _shade_test(ax, frame: pd.DataFrame) -> None:
    """Shade the unseen (test) window."""
    test = frame.index[frame["sample"] == "test"]
    ax.axvspan(test[0], test[-1], color=GREY, alpha=0.12, label="unseen window")


def make_paths_chart(paths, strike: float):
    """A sample of simulated price paths to expiry, with the strike marked."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    steps = range(paths.shape[1])
    for path in paths:
        ax.plot(steps, path, color=STRATEGY, alpha=0.25, linewidth=0.8)
    ax.axhline(strike, color=HOLD, linestyle="--", linewidth=1.2, label="strike")
    ax.set_xlabel("Trading days from today")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_convergence_chart(estimates: list, bs_price: float):
    """Monte Carlo estimates with 95% intervals closing in on Black-Scholes."""
    counts = [e["n_paths"] for e in estimates]
    prices = [e["price"] for e in estimates]
    errors = [e["price"] - e["ci_low"] for e in estimates]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.errorbar(counts, prices, yerr=errors, fmt="o", color=STRATEGY, capsize=4,
                label="Monte Carlo (95% interval)")
    ax.axhline(bs_price, color=HOLD, linewidth=1.2, label="Black-Scholes")
    ax.set_xscale("log")
    ax.set_xlabel("Simulated prices (log scale)")
    ax.set_ylabel("Option price")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def make_zscore_chart(frame: pd.DataFrame, entry: float, exit_z: float):
    """The spread's z-score with the trading bands, unseen window shaded."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(frame.index, frame["z"], color=HOLD, linewidth=0.8)
    for level, style in ((entry, "--"), (-entry, "--"), (exit_z, ":"),
                         (-exit_z, ":")):
        ax.axhline(level, color=STRATEGY, linestyle=style, linewidth=1)
    _shade_test(ax, frame)
    ax.set_ylabel("Spread z-score")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_pair_equity_chart(frame: pd.DataFrame):
    """Growth of 1 from trading the pair, after costs."""
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(frame.index, frame["equity_net"], color=STRATEGY, linewidth=1.2)
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.8)
    _shade_test(ax, frame)
    ax.set_ylabel("Growth of 1")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def make_fundamentals_chart(table: pd.DataFrame):
    """Net income against operating cash flow by fiscal year ($ millions): when
    the bars pull apart, earnings are running ahead of cash."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    spots = np.arange(len(table))
    ax.bar(spots - 0.2, table["net_income"], width=0.4, color=STRATEGY,
           label="Net income")
    ax.bar(spots + 0.2, table["operating_cash_flow"], width=0.4, color=HOLD,
           label="Operating cash flow")
    ax.set_xticks(spots, table["fiscal_year"])
    ax.set_ylabel("$ millions")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig
