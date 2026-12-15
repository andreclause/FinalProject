"""
make_sample_data.py — create the simulated samples (run once; output is committed).

Twelve clearly fictional tickers, SIM-A to SIM-L, each a GARCH(1,1) process with its
own known parameters. Because the truth is known, tests can check the fitting code
recovers it. The prices are NOT real and the app says so wherever they appear.

    python tools/make_sample_data.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))

from quantlab.garch import simulate_garch  # noqa: E402
from quantlab.pairs import simulate_ou  # noqa: E402

N_DAYS = 1500
END = "2026-11-30"
# ticker, description, annual vol, alpha, beta, annual drift, seed
SPECS = [
    ("SIM-A", "Steady large-cap", 0.16, 0.08, 0.90, 0.07, 101),
    ("SIM-B", "Growth, a bit jumpy", 0.24, 0.10, 0.88, 0.10, 102),
    ("SIM-C", "Calm and slow", 0.12, 0.06, 0.92, 0.05, 103),
    ("SIM-D", "Volatile, quick to react", 0.30, 0.12, 0.85, 0.08, 104),
    ("SIM-E", "Little clustering", 0.20, 0.03, 0.50, 0.06, 105),
    ("SIM-F", "Long, persistent storms", 0.22, 0.07, 0.92, 0.07, 106),
    ("SIM-G", "Very volatile", 0.35, 0.15, 0.80, 0.09, 107),
    ("SIM-H", "Defensive", 0.14, 0.07, 0.91, 0.04, 108),
    ("SIM-I", "Near-constant volatility", 0.18, 0.02, 0.30, 0.06, 109),
    ("SIM-J", "Moderate", 0.19, 0.09, 0.89, 0.07, 110),
    ("SIM-K", "Sharp shocks, fast fade", 0.26, 0.14, 0.70, 0.08, 111),
    ("SIM-L", "Slow and persistent", 0.17, 0.05, 0.94, 0.06, 112),
]


def main() -> None:
    """Write data/prices_sample.csv and data/universe_sample.csv."""
    dates = pd.bdate_range(end=END, periods=N_DAYS + 1)
    dates.name = "date"
    prices, truth = {}, []
    for ticker, text, vol, alpha, beta, drift, seed in SPECS:
        daily_var = (vol / np.sqrt(252)) ** 2
        omega = daily_var * (1 - alpha - beta)
        mu = drift / 252
        returns = np.asarray(
            simulate_garch(N_DAYS, omega, alpha, beta, mu=mu, seed=seed))
        prices[ticker] = 100.0 * np.cumprod(np.r_[1.0, 1.0 + returns])
        truth.append({"ticker": ticker, "description": text, "omega": omega,
                      "alpha": alpha, "beta": beta, "annual_vol": vol,
                      "annual_drift": drift, "seed": seed})
    frame = pd.DataFrame(prices, index=dates).round(4)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    frame.to_csv(os.path.join(ROOT, "data", "prices_sample.csv"))
    pd.DataFrame(truth).to_csv(os.path.join(ROOT, "data", "universe_sample.csv"),
                               index=False)
    print(f"Wrote {len(frame)} days for {frame.shape[1]} simulated tickers.")


def make_pairs(dates) -> None:
    """Three simulated pairs with a known answer: one tight (cointegrated, gaps close
    in about 8 days), one that breaks apart after day 950 (inside the unseen
    window), and one unrelated (two independent random walks)."""
    rng = np.random.default_rng(7)
    n = len(dates)
    columns, truth = {}, []
    specs = [("SIM-P1", "tight", None), ("SIM-P2", "breaks", None),
             ("SIM-P3", "unrelated", None)]
    for number, (name, kind, _) in enumerate(specs, start=1):
        log_b = np.log(80.0) + np.cumsum(rng.normal(0.0003, 0.012, n))
        spread = simulate_ou(n, np.log(2) / 8, 0.0, 0.03, seed=20 + number)
        if kind == "breaks":
            drift = np.cumsum(rng.normal(0.0, 0.008, n))
            spread[950:] += drift[950:] - drift[950]
        if kind == "unrelated":
            log_a = np.log(60.0) + np.cumsum(rng.normal(0.0003, 0.012, n))
        else:
            log_a = np.log(60.0) + 0.9 * (log_b - np.log(80.0)) + spread
        columns[f"{name}A"] = np.exp(log_a)
        columns[f"{name}B"] = np.exp(log_b)
        truth.append({"pair": name, "kind": kind,
                      "beta": None if kind == "unrelated" else 0.9,
                      "half_life_days": None if kind == "unrelated" else 8,
                      "break_day": 950 if kind == "breaks" else None})
    pd.DataFrame(columns, index=dates).round(4).to_csv(
        os.path.join(ROOT, "data", "pairs_sample.csv"))
    pd.DataFrame(truth).to_csv(os.path.join(ROOT, "data", "pairs_truth.csv"),
                               index=False)


def fact(start, end, value, filed, form="10-K", fp="FY"):
    """One fact in the SEC companyfacts shape."""
    row = {"end": end, "val": value, "accn": "0000000000-00-000000",
           "fy": int(filed[:4]), "fp": fp, "form": form, "filed": filed}
    if start:
        row["start"] = start
    return row


def make_sec_sample() -> None:
    """A FICTIONAL company in the SEC's companyfacts JSON format. Profits rise while
    operating cash flow falls, so the earnings-quality flags have something to
    find. It includes a restated year, a quarterly 10-Q fact and a change of
    revenue tag, so the parser's rules are exercised."""
    years = range(2020, 2026)
    revenue = [820, 905, 1010, 1090, 1185, 1260]
    income = [61, 70, 82, 88, 104, 126]
    cash = [85, 96, 104, 101, 92, 71]
    assets = [1150, 1220, 1305, 1390, 1500, 1640]
    owed = [640, 670, 700, 730, 790, 900]
    m = 1_000_000

    def flow(values):
        """Annual duration facts."""
        return [fact(f"{y}-01-01", f"{y}-12-31", v * m, f"{y + 1}-02-20")
                for y, v in zip(years, values)]

    def stock(values):
        """Year-end balance-sheet facts."""
        return [fact(None, f"{y}-12-31", v * m, f"{y + 1}-02-20")
                for y, v in zip(years, values)]

    sales = flow(revenue)
    old_tag, new_tag = sales[:2], sales[2:]
    new_tag.append(fact("2023-01-01", "2023-12-31", 1084 * m, "2025-02-20"))
    new_tag.append(fact("2025-01-01", "2025-03-31", 300 * m, "2025-05-01",
                        form="10-Q", fp="Q1"))

    def tag(rows):
        """One us-gaap concept."""
        return {"units": {"USD": rows}}

    facts = {"cik": 0, "entityName": "Example Manufacturing Co. (fictional sample)",
             "facts": {"us-gaap": {
                 "Revenues": tag(old_tag),
                 "RevenueFromContractWithCustomerExcludingAssessedTax": tag(new_tag),
                 "NetIncomeLoss": tag(flow(income)),
                 "NetCashProvidedByUsedInOperatingActivities": tag(flow(cash)),
                 "Assets": tag(stock(assets)),
                 "Liabilities": tag(stock(owed)),
                 "StockholdersEquity": tag(stock([a - b for a, b in
                                                  zip(assets, owed)])),
             }}}
    with open(os.path.join(ROOT, "data", "sec_sample_facts.json"), "w",
              encoding="utf-8") as handle:
        json.dump(facts, handle, indent=1)


if __name__ == "__main__":
    main()
    make_pairs(pd.bdate_range(end=END, periods=N_DAYS + 1, name="date"))
    make_sec_sample()
    print("Wrote the pairs sample and the fictional SEC sample.")
