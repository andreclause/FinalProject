"""
fetch_live.py — save live prices for the peer universe (one request per ticker).

Needs TIINGO_API_KEY in your environment or in a .env file. A free Tiingo account
allows only a few dozen requests an hour, so tickers already saved are skipped and
the script stops with a clear message if the limit is reached.

    python code/fetch_live.py            # every ticker in LIVE_UNIVERSE
    python code/fetch_live.py SPY QQQ    # just these
"""

import sys

from quantlab import FetchError, fetch_prices
from quantlab.extract import saved_tickers
from quantlab.settings import LIVE_UNIVERSE


def main(tickers: list) -> None:
    """Fetch and save each ticker that is not already saved."""
    skip = set(saved_tickers(tickers))
    for ticker in tickers:
        if ticker in skip:
            print(f"{ticker}: already saved")
            continue
        try:
            prices = fetch_prices(ticker)
        except (FetchError, RuntimeError) as problem:
            print(f"{ticker}: {problem}")
            break
        print(f"{ticker}: saved {len(prices)} days")


if __name__ == "__main__":
    main([t.upper() for t in sys.argv[1:]] or LIVE_UNIVERSE)
