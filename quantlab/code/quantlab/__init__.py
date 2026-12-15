"""
quantlab — the pieces of the Quant Lab ticker analyst.

Import from here (`from quantlab import analyze_ticker`) and the file each name
lives in stays an implementation detail.
"""

from .analyze import analyze_ticker, prepare, run_backtest
from .backtest import apply_positions, metrics
from .data import load_sample_prices, load_sample_universe, slice_asof, validate_prices
from .extract import FetchError, fetch_prices, fetch_universe
from .garch import fit_garch11, forecast_vol, simulate_garch
from .glossary import GLOSSARY
from .guards import register_trial, truncation_test
from .narrator import TemplateNarrator, narrate_checked
from .universe import peer_summary, prepare_universe, universe_table
from .verify import verify_narrative

__all__ = [
    "analyze_ticker", "prepare", "run_backtest", "apply_positions", "metrics",
    "load_sample_prices", "load_sample_universe", "slice_asof", "validate_prices",
    "FetchError", "fetch_prices", "fetch_universe", "fit_garch11", "forecast_vol",
    "simulate_garch", "GLOSSARY", "register_trial", "truncation_test",
    "TemplateNarrator", "narrate_checked", "peer_summary", "prepare_universe",
    "universe_table", "verify_narrative",
]
