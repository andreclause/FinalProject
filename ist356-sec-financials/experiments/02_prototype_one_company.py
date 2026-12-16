"""Experiment 2: a flat-script prototype for ONE company.

Gets yearly revenue and net income for Apple, computes net margin, saves a CSV
and draws a quick matplotlib chart. It works, but it is not a pipeline yet:

- the CIK and the User-Agent are hard-coded
- only one company, and one tag per metric
  (older years were filed under the previous tag, "SalesRevenueNet", so they are missing)
- no caching: every run downloads the whole file again
- no error handling: a bad response just crashes

    python experiments/02_prototype_one_company.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import requests

HEADERS = {"User-Agent": "Your Name your.email@example.com"}
url = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
data = requests.get(url, headers=HEADERS).json()
usgaap = data["facts"]["us-gaap"]

revenue = pd.DataFrame(usgaap["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"])
net_income = pd.DataFrame(usgaap["NetIncomeLoss"]["units"]["USD"])


def yearly(df):
    """Keep only full-year numbers from 10-K filings, one per fiscal year end."""
    df = df[(df["form"] == "10-K") & (df["fp"] == "FY")].copy()
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    # 10-Ks also contain quarterly numbers, so keep only ~1-year periods
    df = df[(df["end"] - df["start"]).dt.days > 350]
    # the same year shows up in three 10-Ks; keep the most recently filed one
    df = df.sort_values("filed").drop_duplicates("end", keep="last")
    df["year"] = df["end"].dt.year
    return df[["year", "val"]]


annual = pd.merge(
    yearly(revenue).rename(columns={"val": "revenue"}),
    yearly(net_income).rename(columns={"val": "net_income"}),
    on="year",
)
annual["net_margin"] = annual["net_income"] / annual["revenue"]
print(annual)

annual.to_csv("cache/apple_prototype.csv", index=False)

plt.plot(annual["year"], annual["revenue"] / 1e9, marker="o")
plt.title("Apple revenue ($B)")
plt.show()
