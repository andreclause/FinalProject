"""
glossary.py — plain-English definitions for the terms the app uses.
"""

GLOSSARY = {
    "Ticker": "The short code a stock, fund or index trades under, such as SPY.",
    "Volatility": "How much the price jumps around. Often quoted per year.",
    "GARCH": "A model of volatility that says stormy days tend to follow stormy days.",
    "Volatility targeting": "Holding less when the forecast is stormy and more when "
                            "it is calm, to keep the ride steady.",
    "Sharpe ratio": "Average return per unit of volatility. Higher is better; this "
                    "version ignores the risk-free rate.",
    "Max drawdown": "The worst peak-to-trough fall.",
    "Look-ahead bias": "Letting a test peek at information that would not have "
                       "been known yet.",
    "Unseen (test) data": "Days the model was not fitted on.",
    "Basis point": "One hundredth of one percent.",
    "Black-Scholes": "A formula for the price of an option, assuming constant "
                     "volatility and lognormal prices.",
    "Monte Carlo": "Estimating a value by simulating many random outcomes and "
                   "averaging them.",
    "Cointegration": "Two prices that wander but keep a stable gap between them.",
    "Half-life": "How many days it takes for half of a gap to close.",
    "Accruals ratio": "Net income minus operating cash flow, over average assets: "
                      "how far earnings ran ahead of cash.",
    "Cash conversion": "Operating cash flow as a share of net income.",
}
