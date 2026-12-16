# How Healthy Is This Company? An SEC Financials Pipeline

This project answers a simple question for students and beginner investors: **how do well-known companies compare on profitability, growth and debt, and how has that changed over the last decade?** Instead of copying numbers from finance websites, the pipeline pulls the figures companies officially report to the U.S. Securities and Exchange Commission in their 10-K annual reports. It downloads them with the SEC's free EDGAR API and caches them. It then cleans the inconsistent tags and duplicate filings into one table with a row for each company and fiscal year, and adds ratios (net and operating margin, revenue growth, return on equity, liabilities-to-equity). A Streamlit dashboard lets you compare up to eight companies with Plotly charts and short written takeaways.

## How to install and run

1. **Open the repo in the dev container.** Use a GitHub Codespace, or clone it and pick **Reopen in Container** in VS Code. Packages in `requirements.txt` install automatically. If you're not in the container, run `pip install -r requirements.txt`.
2. **Say who you are to the SEC.** The SEC needs a name and email on every automated request, and there is no API key.
   ```bash
   cp .env.example .env
   # then edit .env:  SEC_USER_AGENT="Your Name your.email@syr.edu"
   ```
   `.env` is in `.gitignore`, so it is never committed.
3. **Run the pipeline** from the repo root:
   ```bash
   python code/pipeline.py                  # default 8 companies
   python code/pipeline.py AAPL COST NFLX   # or choose your own tickers
   python code/pipeline.py --refresh        # ignore the cache and download again
   python code/pipeline.py --offline        # use only files already in cache/raw
   ```
   The first run downloads one file per company into `cache/raw/` (a few seconds). Later runs reuse those files for 7 days. The output is `cache/company_financials.csv`.
4. **Open the dashboard:**
   ```bash
   streamlit run code/dashboard.py
   ```
5. **Run the tests.** They use made-up sample files, so they need no internet or `.env`:
   ```bash
   pytest tests
   ```

## Data sources

| Source | What it gives | Access |
| --- | --- | --- |
| [SEC company tickers file](https://www.sec.gov/files/company_tickers.json) | Maps each ticker (AAPL) to the SEC's company ID (CIK) | Free, no key; User-Agent header required |
| [SEC EDGAR XBRL "companyfacts" API](https://www.sec.gov/edgar/sec-api-documentation) (`https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`) | Every financial number a company has filed in its 10-K and 10-Q reports | Free, no key; User-Agent header required; at most 10 requests/second ([SEC fair access](https://www.sec.gov/os/accessing-edgar-data)) |

Default companies: Apple, Microsoft, NVIDIA, Amazon, Tesla, Walmart, Coca-Cola and Nike. They come from different industries, so the margins vary a lot.

## How the pipeline works

```
code/pipeline.py   run everything:  acquire -> transform -> save
code/sec_client.py acquire:  requests + User-Agent from .env, retries, JSON cache in cache/raw/
code/transform.py  transform: nested JSON -> long table -> one row per company-year -> ratios
code/dashboard.py  Streamlit + Plotly dashboard that reads cache/company_financials.csv
code/config.py     tickers, XBRL tags per metric, paths, limits
tests/             unit tests (transform, SEC client) and smoke tests (pipeline CLI, dashboard)
experiments/       early exploration and prototype scripts (kept to show how the code evolved)
```

| Course unit | Technique | Where and why |
| --- | --- | --- |
| Python (1) | Functions, modules, docstrings, files with context managers, pytest | Separate modules for acquire, transform and display. JSON is read and written with `with open(...)`. Unit tests and smoke tests run against sample files. |
| Web APIs (4) | `requests` with headers, error handling, caching | The SEC refuses requests with no User-Agent (403), so the header is read from `.env`. The client retries 429 and 5xx responses with growing waits, and fails fast on 404 and 403. Each response is cached because the files are several MB and the SEC asks users not to re-download. If a download fails, the client falls back to an older cached copy. |
| Data wrangling (3) | `concat` | Facts arrive as one list per tag per company, so they're stacked into one long table. |
|  | `merge` (left join + `indicator`) | Requested tickers are joined to the SEC ticker list, which shows typos and unknown tickers instead of silently dropping them. Company names are joined onto the results. |
|  | Filtering, `sort_values` + `drop_duplicates` | Keeps only full-year 10-K numbers. Each year appears in three 10-Ks and sometimes under two tags, so the code keeps the preferred tag and, within it, the latest filing (which includes restatements). |
|  | `pivot` / `melt` | Long to wide gives one row per company-year so ratios are plain column math. Wide to long feeds the grouped bar chart. |
|  | `groupby` + `shift`, `idxmax` | Revenue growth compares a company only to its own previous year, and is left blank if a year is missing. `idxmax` finds each company's latest year. |
|  | `apply` with a row function, `apply` with a `lambda` | `health_summary` mixes several columns with if/else logic, which is why it's a row function. A lambda fixes ALL-CAPS company names. |
|  | Strings and dates | Tickers are cleaned (`brk.b` becomes `BRK-B`) and CIKs zero-padded (`zfill`). Dates are parsed so period length decides whether a fact covers a full year. Fiscal years are labeled from end dates. |
| UI (2) | Streamlit widgets, `st.cache_data` | Sidebar filters for companies, years and metric. The CSV is loaded once and cached across reruns. |
| Visualization (6) | Plotly Express | Line chart of the chosen metric over time and grouped bars of the latest-year ratios. Each company keeps a fixed color. |

## Development history

The commit history shows the steps from first look to final version:

1. `experiments/01_explore_one_company.py`: first look at the SEC JSON for one company. Everything is hard-coded.
2. `experiments/02_prototype_one_company.py`: a flat script for one company. It has one tag per metric, no caching and no error handling, and the User-Agent is hard-coded. Because it reads only one revenue tag, older years that were filed under the previous tag name (`SalesRevenueNet`) are missing.
3. SEC client module: the User-Agent moves to `.env`, and caching, retries and clear error messages are added.
4. Transform module plus tests: several tags per metric, period-length and duplicate filtering, pivot, ratios.
5. Pipeline CLI with `--offline` and `--refresh`, plus smoke tests. The template example is removed.
6. Streamlit dashboard.

## Known limitations

- **Tag coverage.** Each metric reads from a short, hand-picked list of XBRL tags. Companies that use other tags show blanks. Banks and insurers mostly don't fit, because they don't report "revenue" or "operating income" the same way.
- **Fiscal years differ.** Walmart's FY2024 ends in January 2024 and Apple's ends in September 2024. Comparisons line up each company's own fiscal year, not calendar years. Fiscal-year labels come from the end date, so a company that names its year differently (Target, for example) will be off by one.
- **Estimated liabilities.** If total liabilities isn't reported, it's computed as assets minus equity, which also counts noncontrolling interests. These rows are flagged in `liabilities_estimated`.
- **Annual data only.** There are no quarterly numbers and no stock prices, so there are no valuation ratios such as P/E.
- **Simple labels.** The summary labels use fixed rule-of-thumb thresholds. They are not investment advice.
- **Testing.** The automated tests use made-up sample files. No automated test compares the real output with the companies' published 10-K figures.

## AI use statement

I used **Claude (Anthropic, Claude Opus 5.5 on claude.ai)** for this project, as the course AI policy allows:

- **Choosing the project:** Claude suggested three finance pipeline ideas and I chose the SEC company financials one.
- **Code:** Claude wrote the first versions of the experiment scripts, the modules in `code/`, the tests and the sample test data in `tests/fixtures/`, in the order shown in the commit history.
- **README:** Claude drafted this README.
- **Claude's limits:** Claude couldn't reach the SEC from its environment, so it tested only on made-up sample data. The first real run against the SEC was mine.

What I did and verified myself:

- TODO: e.g. ran the pipeline in my Codespace, compared Apple's and Walmart's revenue and net income for one year with their 10-K filings, picked the companies.
- TODO: describe at least one place where Claude's output was wrong, incomplete or needed changing, how you noticed, and what you changed.
