"""Experiment 1: what does the SEC companyfacts JSON actually look like?

First look at the data for one company (Apple, CIK 320193) before writing
anything reusable. Everything is hard-coded on purpose; this is a scratch file.

    python experiments/01_explore_one_company.py
"""

import json

import requests

# The SEC rejects requests that don't say who is asking (403 Forbidden).
# Hard-coded here for the first try -- later moved to a .env file.
HEADERS = {"User-Agent": "Your Name your.email@example.com"}

url = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"
response = requests.get(url, headers=HEADERS)
print("status:", response.status_code)

data = response.json()

# Top level: cik, entityName, facts
print(data.keys())
print(data["entityName"])

# facts is split by taxonomy ("dei" = cover page info, "us-gaap" = financial statements)
print(data["facts"].keys())

# How many different concepts (tags) does Apple report?
usgaap = data["facts"]["us-gaap"]
print("us-gaap concepts:", len(usgaap))

# Look for anything that sounds like revenue
revenue_tags = [tag for tag in usgaap if "Revenue" in tag]
print(revenue_tags)

# Each concept -> units -> list of facts (one dict per reported number)
tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
facts = usgaap[tag]["units"]["USD"]
print(len(facts), "facts for", tag)
print(json.dumps(facts[:3], indent=2))

# Notes to self after looking at the output:
# - each fact has start, end, val, accn, fy, fp, form, filed (and sometimes frame)
# - 10-Q facts are quarterly, 10-K facts are yearly, but a 10-K ALSO repeats the
#   previous two years for comparison, so "fy" is the year of the FILING, not of the number
# - balance sheet items (Assets) have no "start", only an "end" date
