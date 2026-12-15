"""
settings.py — names, paths and numbers the whole package shares.

Read this file first. Every threshold the app uses (what counts as "helped", when to
warn, how big the costs are) is defined here once, with the reason beside it. They
are rules of thumb, not laws: change one here and every table, warning and
explanation follows.

Your API key
------------
Live prices come from Tiingo (https://www.tiingo.com), which needs a free API key.
Put it in a file named `.env` at the root of this repository, one line:

    TIINGO_API_KEY=your-key-here

`.env` is in `.gitignore`, so git will not offer to commit it. A Codespaces secret
named `TIINGO_API_KEY` works too. Nothing here *needs* a key: the sample data runs
offline, and the app says so when it is showing the sample.
"""

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")
LIVE_DIR = os.path.join(DATA_DIR, "live")

SAMPLE_PRICES_FILE = os.path.join(DATA_DIR, "prices_sample.csv")
SAMPLE_UNIVERSE_FILE = os.path.join(DATA_DIR, "universe_sample.csv")
SAMPLE_PAIRS_FILE = os.path.join(DATA_DIR, "pairs_sample.csv")
SAMPLE_PAIRS_TRUTH = os.path.join(DATA_DIR, "pairs_truth.csv")
SAMPLE_SEC_FILE = os.path.join(DATA_DIR, "sec_sample_facts.json")
OUTPUT_DIR = os.path.join(DATA_DIR, "output")

# --- Time ---------------------------------------------------------------------------
TRADING_DAYS = 252          # trading days in a year: turns daily numbers into yearly
ROLL_WINDOW = 63            # about three months of trading days
TRAIN_FRACTION = 0.6        # the first 60% of the history trains the model
MIN_HISTORY_DAYS = 252      # less than a year of prices triggers a warning
MIN_TEST_DAYS = 250         # a test window shorter than this proves little

# --- The strategy -------------------------------------------------------------------
TARGET_VOL = 0.15           # aim for 15% annualized volatility
MAX_LEVERAGE = 2.0          # never hold more than 2x the asset
COST_BPS = 5.0              # 5 basis points (0.05%) of every trade, a rough fee
REBALANCE_BAND = 0.10       # leave the position alone unless the target moves 0.10

DEFAULT_SETTINGS = {
    "target_vol": TARGET_VOL,
    "max_leverage": MAX_LEVERAGE,
    "cost_bps": COST_BPS,
}

# --- Headlines: one of four verdicts, decided by code (never by the narrator) -------
HELPED = "helped"
NO_CLEAR_DIFFERENCE = "no_clear_difference"
HURT = "hurt"
INCONCLUSIVE = "inconclusive"
HEADLINES = [HELPED, NO_CLEAR_DIFFERENCE, HURT, INCONCLUSIVE]

# "helped": a steadier ride (rolling volatility varies at least 10% less) without
# giving up risk-adjusted return (Sharpe at most 0.05 lower) or drawing down more.
HELPED_MIN_VOL_STABILITY = 0.10
HELPED_MIN_SHARPE_CHANGE = -0.05
# "hurt": clearly worse risk-adjusted return, or a clearly deeper drawdown.
HURT_MAX_SHARPE_CHANGE = -0.30
HURT_MAX_DRAWDOWN_REDUCTION = -0.05

# --- Warnings (rules of thumb) ------------------------------------------------------
HIGH_SHARPE = 3.0           # a Sharpe ratio this high usually means a mistake
MIN_TRADES = 10             # fewer rebalances than this is too few to judge
POOR_FIT_PERSISTENCE = 0.999    # alpha + beta this close to 1: the model is unsure
MIN_ALPHA = 0.005           # alpha this small: no volatility clustering to forecast

# --- Preset questions: the only thing a user can ask --------------------------------
Q_RISK = "How risky is this ticker?"
Q_HELPED = "Would volatility targeting have helped?"
Q_TRUST = "Can I trust this result?"
Q_SIMPLE = "Explain this simply."
PRESETS = [Q_RISK, Q_HELPED, Q_TRUST, Q_SIMPLE]

# --- What the peer comparison ranks (higher is better for every one) ----------------
PEER_METRICS = ["sharpe_change", "drawdown_reduction", "vol_stability_gain"]

# --- Words the app always shows -----------------------------------------------------
DISCLAIMER = (
    "Backtests use historical or simulated data and are not predictions or advice."
)
UNSEEN = "Tested on data the model had not seen."
BADGE_PASS = (
    "Number-checked: every number in this explanation was checked against the "
    "calculations below ({matched} of {checked} matched)."
)
BADGE_FALLBACK = (
    "The AI explanation did not pass the number check, so a standard template "
    "explanation is shown."
)
SIMULATED_NOTICE = (
    "These prices are simulated, not real. The model that made them is a GARCH "
    "process, so this sample shows how the tool works, not how markets behave."
)
CACHED_NOTICE = "Showing saved live prices from {fetched}. They were not just fetched."

# --- Live data (Tiingo end-of-day prices) -------------------------------------------
TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
API_KEY_NAME = "TIINGO_API_KEY"
PROVIDER = "Tiingo"
REQUEST_TIMEOUT = 20        # seconds
LIVE_START = "2018-01-01"
LIVE_UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT",
                 "GLD", "XLF", "XLK", "XLE", "XLV", "XLU"]


def _read_env_file(path: str) -> dict:
    """The NAME=value lines of a `.env` file, or an empty dict if there is none."""
    values = {}
    if not os.path.exists(path):
        return values
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, _, value = line.partition("=")
                values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def _secret(name: str) -> str:
    """A value from the environment, else from `.env`, else an empty string."""
    value = os.environ.get(name, "").strip()
    if not value:
        value = _read_env_file(os.path.join(REPO_ROOT, ".env")).get(name, "")
    return value


def get_api_key() -> str:
    """Your Tiingo key, from the TIINGO_API_KEY environment variable or `.env`."""
    key = _secret(API_KEY_NAME)
    if not key:
        raise RuntimeError(
            "No API key found. Create a file named .env at the root of the "
            "repository containing one line, TIINGO_API_KEY=your-key-here (a free "
            "key is on your Tiingo account page, https://www.tiingo.com)."
        )
    return key


def get_sec_user_agent() -> str:
    """Who you are, for SEC EDGAR: the SEC asks every program to say so."""
    agent = _secret(SEC_AGENT_NAME)
    if not agent:
        raise RuntimeError(
            "The SEC asks every program to identify itself. Add one line to your "
            ".env file: SEC_USER_AGENT=Your Name your.email@syr.edu"
        )
    return agent


# --- Options pricing ----------------------------------------------------------------
RISK_FREE_RATE = 0.04       # an ASSUMED yearly rate; use a current Treasury yield
OPTION_DAYS = 30            # calendar days to expiry by default
STRIKE_PCT = 1.0            # strike as a share of today's price (1.0 = at the money)
MC_PATHS = 20_000           # Monte Carlo paths by default
MC_COUNTS = [500, 2_000, 10_000, 50_000, 200_000]    # for the convergence chart
CONFIDENCE = 0.95           # Monte Carlo confidence interval
Z_CONFIDENCE = 1.96         # the normal quantile that goes with 95%
CALENDAR_DAYS = 365         # days in a year for option time to expiry

# --- Pairs trading ------------------------------------------------------------------
PAIR_ENTRY_Z = 2.0          # open a trade when the spread is 2 standard deviations out
PAIR_EXIT_Z = 0.5           # close it when the spread is back within 0.5
PAIR_MIN_TRADES = 6         # fewer position changes than this: too few to judge
PAIR_MIN_SHARPE = 0.5       # "worked" needs at least this Sharpe on unseen data
PAIR_MAX_HALF_LIFE = 60     # days; slower than this, trades are held a long time
# Engle-Granger cointegration test, two series with a constant (MacKinnon,
# asymptotic). The statistic must be BELOW the critical value.
EG_CRITICAL = {"1%": -3.90, "5%": -3.34, "10%": -3.04}
# Dickey-Fuller with no constant, for the frozen spread on the unseen window.
DF_CRITICAL = {"1%": -2.57, "5%": -1.94, "10%": -1.62}
PAIR_WORKED = "worked"
PAIR_WEAK = "weak"
PAIR_FAILED = "did_not_work"
PAIR_HEADLINES = [PAIR_WORKED, PAIR_WEAK, PAIR_FAILED, INCONCLUSIVE]
SAMPLE_PAIRS = {
    "Tight pair (SIM-P1A / SIM-P1B)": ("SIM-P1A", "SIM-P1B"),
    "Pair that breaks apart (SIM-P2A / SIM-P2B)": ("SIM-P2A", "SIM-P2B"),
    "Unrelated pair (SIM-P3A / SIM-P3B)": ("SIM-P3A", "SIM-P3B"),
}
LIVE_PAIR = ("XLF", "SPY")

# --- SEC fundamentals (EDGAR) -------------------------------------------------------
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_AGENT_NAME = "SEC_USER_AGENT"
SEC_DIR = os.path.join(LIVE_DIR, "sec")
FUNDAMENTAL_YEARS = 5       # fiscal years shown
HIGH_ACCRUALS = 0.10        # accruals above 10% of assets: an earnings-quality flag
MIN_CASH_CONVERSION = 0.8   # operating cash flow below 80% of net income: a flag
# Each line item and the us-gaap tags that can hold it, in order of preference.
SEC_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
SEC_INSTANT = ["total_assets", "total_liabilities", "equity"]   # balance-sheet items
SEC_NOTICE = (
    "This is a FICTIONAL company in the SEC's data format, so the tab works offline. "
    "In live mode, type a company ticker (funds and ETFs do not file these)."
)
