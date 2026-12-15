# Quant Lab: Ticker Analyst

IST 356 final project.

## What it does

Quant Lab answers one question about any ticker (the short trading code of a stock
or fund, like `SPY`): **does scaling your exposure by forecast volatility beat simply
holding it, when tested on data the model had not seen and after trading costs, and
how far should you trust that answer?** The pipeline gets daily prices with code
(the Tiingo API, or a simulated sample that works offline), fits a GARCH(1,1)
volatility model on a training window only, backtests volatility targeting against
buy-and-hold with costs, runs look-ahead and overfitting checks, compares the ticker
with eleven peers, saves every result to `data/output/`, and shows it in a Streamlit
dashboard with a plain-English explanation whose numbers are machine-checked. Three
further tabs reuse the same data for related questions: what the volatility forecast
is worth as an option (Black-Scholes against Monte Carlo), whether two tickers can be
traded as a pair (cointegration and an Ornstein-Uhlenbeck fit), and what a company's
SEC filings say about the quality of its earnings. It is a learning tool: backtests
are not predictions, and nothing here is investment advice.

## Install and run

```
pip install -r requirements.txt
pytest                                   # all tests
ruff check                               # code style (no output = pass)
python code/pipeline.py                  # run the pipeline, save data/output/sample/
streamlit run code/dashboard.py          # the dashboard
uvicorn api:app --app-dir code --port 28000   # the API; docs at /docs
```

The sample data works with no keys and no network. For live data, create a file
named `.env` in the repository root (it is in `.gitignore`, so it is never
committed):

```
TIINGO_API_KEY=your-free-tiingo-key
SEC_USER_AGENT=Your Name your.email@syr.edu
```

Then `python code/fetch_live.py` saves prices for the twelve live peers (one request
each), `python code/pipeline.py live` saves the live outputs, and the dashboard's
**Data** menu switches to live.

## Data sources

| Source | What | How | Notes |
|---|---|---|---|
| Simulated sample | 12 fictional tickers `SIM-A` to `SIM-L`; 3 fictional pairs; 1 fictional company | `tools/make_sample_data.py` (seeded) | Known true parameters, so the tests can check the models recover them. Labeled simulated wherever shown. |
| [Tiingo](https://www.tiingo.com) end-of-day API | Adjusted daily closes (`adjClose`) | `quantlab/extract.py`, `requests`, saved to `data/live/` | Free key. Free accounts have request limits and personal-use terms; check Tiingo's current terms. |
| [SEC EDGAR](https://www.sec.gov/os/accessing-edgar-data) XBRL API | Annual 10-K line items (`companyfacts`) and the ticker-to-CIK list | `quantlab/fundamentals.py`, saved to `data/live/sec/` | No key; the SEC asks every program to send a User-Agent naming you and to stay under 10 requests a second. Funds and ETFs have no company facts. |

## AI use statement

*Edit this into your own words before submitting; the syllabus asks you to
"explicitly and fully indicate which tools were used and describe how they were
used."*

I used **Claude (Anthropic), through claude.ai**, throughout this project.

- **Idea and plan:** Claude helped me develop and narrow the idea, ran a five-role
  critique of it, and wrote the planning documents in `history/planning/`.
- **Code, tests and documentation:** Claude wrote the code in `code/`, the tests in
  `tests/`, the sample-data script in `tools/` and this README, and ran the tests
  and `ruff check` in its own workspace. Some parts could not be run there
  (Streamlit, Plotly and FastAPI were not installed; no network for Tiingo or the
  SEC). I ran those myself.
- **What I did:** chose the topic and the question, made the scope decisions
  (recorded in `history/`), reviewed and ran the code, and recorded both videos.
- **Where the AI was wrong:** see `history/README.md`, plus what I found myself.

The app itself calls no AI model. Its explanations are filled-in templates, and
`quantlab/verify.py` checks every number in them against the computed results.

## What you see in the dashboard

| Tab | Question it answers |
|---|---|
| Analysis | Would volatility targeting have helped this ticker? Verdict: helped, no clear difference, hurt, or inconclusive. |
| Can you trust this? | Warnings, the look-ahead test, the trial counter, forecast vs realized volatility. |
| Compared with peers | The same test on eleven other tickers, as a heatmap. |
| Options pricing | What the GARCH volatility forecast is worth as an option: Black-Scholes vs Monte Carlo, with convergence. |
| Pairs trading | Do two tickers move together closely enough to trade the gap? Cointegration, OU half-life, backtest. |
| Fundamentals | Line items and ratios from 10-K filings, with earnings-quality flags (accruals, cash conversion). |
| About the data | Source, dates, the saved pipeline output, a JSON download. |

## Course techniques

| Technique | Where | Why it fits |
|---|---|---|
| Modules, packages, docstrings, `ruff` | `code/quantlab/` | One rule per place, so each part can be tested alone |
| Testing: unit, pipeline, code structure (`ast`) | `tests/` | Known-answer tests on simulated data; structural look-ahead checks |
| `requests`, API keys in `.env`, caching, friendly errors | `extract.py`, `fundamentals.py`, `settings.py` | Free APIs with request limits: fetch once, save, reuse |
| pandas: concat/merge, apply, groupby, pivot, melt, rolling, dates | `data.py`, `universe.py`, `fundamentals.py`, `backtest.py` | Aligning tickers on dates, the long peer table, annual filings |
| Saved output (JSON, CSV) | `pipeline.save_outputs`, `data/output/` | "Suitable for downstream use" |
| Streamlit (lazy tabs, caching, widgets, `AppTest`) | `dashboard.py`, `pipeline.run` | The dashboard only assembles; the pipeline computes |
| FastAPI | `api.py` | The same results over HTTP |
| matplotlib, seaborn, Plotly | `quantlab/charts.py` | Each chart returns a figure; the app decides where it goes |

## How the guards work

- **Look-ahead bias:** a forecast made at the close of day *t* is for day *t+1*.
  `backtest.apply_positions` is the only place a position moves forward a day, and
  `data.slice_asof` is the only place data is cut by date. `tests/test_code.py` checks
  both by reading the source. Models are fitted on the training window and frozen. The
  truncation test deletes the future and checks earlier positions do not change. This
  *guards against* look-ahead bias; it cannot prove there is none.
- **Overfitting:** train and test are scored separately. The verdict comes from fixed
  thresholds in `settings.py`. A session trial counter and warnings (Sharpe above 3,
  too few trades, short history, zero costs, poor model fit, a pair that broke
  apart) flag weak results.
- **Explanations:** the narrator only reads the computed results. The verifier checks
  every number and date, bans overclaiming words, and requires every warning to be
  shown.

## Layout

```
code/
  quantlab/        settings, fmt, data, extract, garch, backtest, guards, analyze,
                   universe, options, pairs, fundamentals, verify, narrator,
                   glossary, charts
  pipeline.py      build, analyze_for, options_for, pairs_for, fundamentals_for,
                   save_outputs
  dashboard.py     the Streamlit app
  api.py           FastAPI
  explore.py       the exploratory version
  check_results.py prints the gate checks
  fetch_live.py    saves live prices for the peer universe
data/              samples; output/ (saved results); live/ (ignored by git)
history/           how the project evolved, with the planning documents
tests/             test_unit.py, test_pipeline.py, test_code.py, helpers.py
tools/             make_sample_data.py
rubric.json        the syllabus grading, as a self-check
```

## Development history

`code/explore.py` is the first working version: one file, no costs, no guards.
`code/quantlab/` is the refactor. `history/README.md` tells the story in between,
including mistakes and how they were caught. Commit in real stages as you continue,
because the syllabus grades the history.

## Video checklists (from the syllabus)

**Video 1, 3:00 hard limit, screen recording:** the problem and audience; the data
and how you get it; an end-to-end run (you may speed up slow steps, but never fake
output); what the output and charts mean.

**Video 2, 7:00 hard limit, on camera:** why these sources and techniques, and what
did not work; a walkthrough of at least three meaningful parts of the code and the
course concept each reflects; how the code evolved (`history/`, commits); AI use,
with at least one example where the AI was wrong and how it was fixed; specific
weaknesses and a prioritized improvement plan. Use talking points; don't read a
script.
