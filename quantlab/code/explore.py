"""
explore.py — the exploratory version: the same idea, written the way it was first
worked out, in one place with prints. Kept to show how the production package
(code/quantlab/) was refactored out of it. Run: python code/explore.py
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

prices = pd.read_csv("data/prices_sample.csv", index_col="date", parse_dates=True)
ret = prices["SIM-A"].pct_change().dropna()
split = int(len(ret) * 0.6)
train = ret.iloc[:split] * 100


def nll(p):
    """Negative GARCH(1,1) log-likelihood, a plain loop."""
    omega, alpha, beta = p
    e = train.values - train.values.mean()
    var = np.empty(len(e))
    var[0] = e.var()
    for t in range(1, len(e)):
        var[t] = omega + alpha * e[t - 1] ** 2 + beta * var[t - 1]
    return 0.5 * np.sum(np.log(var) + e**2 / var)


fit = minimize(nll, [0.05, 0.05, 0.9], bounds=[(1e-8, None), (0, 1), (0, 1)])
omega, alpha, beta = fit.x
print("omega, alpha, beta:", fit.x.round(4))

# forecast the NEXT day's vol, size the position, then shift ONE day (the easy bug)
e = ret.values * 100 - train.values.mean()
var = np.empty(len(e))
var[0] = train.var()
for t in range(1, len(e)):
    var[t] = omega + alpha * e[t - 1] ** 2 + beta * var[t - 1]
nxt = np.sqrt(omega + alpha * e**2 + beta * var) / 100
weight = np.clip((0.15 / np.sqrt(252)) / nxt, 0, 2)
held = pd.Series(weight, index=ret.index).shift(1).fillna(0)
strat = held * ret
test = slice(split, None)
for name, r in [("strategy (no costs)", strat.iloc[test]),
                ("buy-hold", ret.iloc[test])]:
    print(name, "Sharpe", round(r.mean() / r.std() * np.sqrt(252), 2))
