# PROJECT.md — Quant Lab: Ticker Analyst (IST 356 final project)

Every agent reads this file at the start of every conversation and again whenever it is unsure of a rule. If this file and a request conflict, stop and ask the executive agent.

Revision 2 (2026-12-01): reframed from a model zoo into one ticker-first analysis, after two Council reviews. Changes are listed in section 12.

## 1. What we are building

**The one-sentence question:** For any ticker, does volatility-based exposure scaling beat holding it, tested on data the model had not seen and after costs, and how far should you trust that answer?

**The user story:** the user types a ticker (for example SPY), picks a preset question, and gets a plain-English report with the numbers, the charts, a "can you trust this?" panel, and proof that every number in the explanation was checked against the calculations.

**The plain-language framing (shown at the top of the app):** Volatility targeting means holding less when markets get shaky, so the ride is smoother. This tool tests whether that would have helped, and says so plainly when it did not.

**Pipeline:**
```
Ticker -> Extract (API, cache) -> Clean (validate) -> Analyze (GARCH forecast, backtest)
       -> Guards (bias checks) -> Narrate (template, then LLM) -> Verify (numbers) -> Streamlit + FastAPI
```

**Why a small universe:** one ticker is an anecdote. The pipeline also runs the same analysis on a small universe (target 10 to 15 liquid tickers/ETFs; size depends on the API limits found in the API test) so a single ticker can be shown in context ("better than 7 of 12 in the set"). This uses groupby, pivot, and melt.

**Core:** extract, clean, GARCH forecast, vol-targeting backtest with costs, guards, universe comparison, template narrator, verifier, Streamlit app, FastAPI `/analyze/{ticker}` endpoint, cached sample outputs for the demo.
**Stretch, in this order:** LLM narrator behind the same interface (with a provider comparison), Black-Scholes vs Monte Carlo tab, EDGAR fundamentals panel (filing-date handling), OU pairs.
**Dropped:** portfolios, free-text question routing, a "new to finance" toggle (use a static glossary).

Course requirement: submit BOTH an exploratory version (notebooks) and a refactored production version (src/), plus a simple visualization or dashboard. Explain every design choice. AI use must be disclosed (see LOG.md).

## 2. Non-negotiable rules

1. **One place shifts.** Signals are decided at the close of day t. `backtest.apply_positions` is the ONLY function that shifts positions by one day. No other module calls `.shift()` on a position or signal.
2. **One place filters dates.** `clean.slice_asof(df, date)` is the only way to cut data by date.
3. **No future data.** Never use negative shifts, centered rolling windows, or statistics computed on the full sample and then applied inside it.
4. **Fit on past, freeze, then test.** Parameters (GARCH parameters, any z-score mean and std) come from a training window only. Time-ordered splits only. Never shuffle rows.
5. **Seeds are fixed** for every random draw. Default seed lives in `config.py`.
6. **Known answer first.** Every model is verified on simulated data with a known true answer before it touches real data.
7. **Tests before code.** The test for a function exists before the function is accepted. The agent that writes the code does not write its only test.
8. **Stay in your lane.** Edit only the files your role sheet allows. To change a contract, ask the executive.
9. **No logic in the app.** `app.py` and `api.py` call functions and display or return results.
10. **Every claim is checked by running something.** Report test output, not impressions. Never say "done" without pasting the passing test run.
11. **Do not invent data sources or APIs.** The executive chooses the provider after checking current terms and rate limits.
12. **Honest wording.** Say "guards against look-ahead," never "no bias." Results are backtests, not predictions. Never give buy or sell advice.
13. **The narrator never calculates.** Every number in a narrative comes from the analysis JSON (section 4). The narrator may format numbers (percent, rounding) but not derive new ones.
14. **The verdict is computed by code,** not by the narrator. `analysis["headline"]` is one of `helped`, `no_clear_difference`, `hurt`, `inconclusive`, set by a rule in `config.py`. The narrator must use it.
15. **Every narrative passes the verifier before display.** If it fails, regenerate once, then fall back to the template narrator and show the fallback notice.
16. **Plain language.** Every technical term shown to the user has a one-line plain explanation (static glossary). "Out of sample" is shown as "tested on data the model had not seen."
17. **The demo works with no key and no network.** A cached sample analysis (several tickers) is committed to the repo and the app loads it when live data or the LLM is unavailable. The cache must be labeled as cached, with its date.
18. **Secrets never enter the repo.** API keys live in environment variables only.
19. **Presets only.** The app answers a fixed set of questions (section 6). No free-text routing.

## 3. Repo layout

```
quantlab/
  PROJECT.md  AGENTS.md  LOG.md  README.md
  config.py                 seeds, thresholds, paths, headline rule, universe list
  notebooks/                exploratory versions (submit these)
  src/
    extract.py              fetch + cache
    clean.py                validate_prices, slice_asof, align
    models/garch.py         core
    models/bsm_mc.py        stretch
    models/ou_pairs.py      stretch
    backtest.py             apply_positions, metrics
    guards.py               truncation test, result_warnings
    universe.py             batch analysis, long format -> pivot, percentiles
    analyze.py              builds the analysis JSON for one ticker
    narrator.py             Narrator interface, TemplateNarrator, (stretch) LLMNarrator
    verify.py               verify_numbers, forbidden-language check
    glossary.py             static plain-language terms
    app.py                  Streamlit
    api.py                  FastAPI
  tests/  tests/fixtures/
  data/raw  data/clean  data/results  data/cache_examples
  main.py                   runner with --stage option
```

## 4. Contracts (change only through the executive)

**Clean prices** (`data/clean/*.parquet`): DataFrame, index = DatetimeIndex named `date`, tz-naive, sorted ascending, unique. One column per ticker holding ADJUSTED close, float, no NaN. Fewer than 252 rows raises a warning, not an error. `clean.validate_prices(df)` raises ValueError with a specific message when the contract is broken.

**Core model functions** (pure, no file or network access):
- `garch.fit_garch11(returns) -> dict(mu, omega, alpha, beta)`
- `garch.forecast_vol(returns, params) -> Series` (value at date t is the forecast for t+1)
- `garch.vol_target_weights(forecast_vol, target_ann_vol, max_leverage) -> Series`

**Backtest:**
- `backtest.apply_positions(position, asset_returns, cost_bps) -> DataFrame[position, gross_return, cost, net_return, equity_gross, equity_net, sample]` where `sample` is "train" or "test"
- `backtest.metrics(net_returns) -> dict(sharpe, ann_vol, max_drawdown, n_trades)`; Sharpe is annualized with sqrt(252) on raw returns (no risk-free rate; say so in the UI)

**Guards:**
- `guards.truncation_test(signal_fn, data, cut_date) -> bool`
- `guards.result_warnings(metrics, history_days, cost_bps, coint_p=None, trials=0) -> list[dict(level, code, message)]`

**Universe:**
- `universe.run_universe(tickers, config) -> DataFrame` in long format with columns `ticker, metric, value, sample`
- `universe.percentile(long_df, ticker, metric, sample) -> float` (share of the other tickers this ticker beats; document direction per metric)

**Analysis JSON** (built by `analyze.py`; the only input to the narrator). Values are decimals (0.153 means 15.3%).
```
{
  "ticker": "SPY",
  "as_of": "2026-12-01",
  "data": {"start": "...", "end": "...", "n_days": 1258, "provider": "...", "cached": false},
  "risk": {"realized_ann_vol": 0.153, "forecast_ann_vol_next_day": 0.171,
           "garch": {"omega": 0.0, "alpha": 0.08, "beta": 0.90, "persistence": 0.98}},
  "strategy": {"target_ann_vol": 0.15, "max_leverage": 2.0, "cost_bps": 5,
               "train": {"start": "...", "end": "...",
                         "strategy": {"sharpe": 0.0, "ann_vol": 0.0, "max_drawdown": 0.0, "n_trades": 0},
                         "buy_hold": {"sharpe": 0.0, "ann_vol": 0.0, "max_drawdown": 0.0}},
               "test":  {"start": "...", "end": "...", "strategy": {...}, "buy_hold": {...}}},
  "peers": {"n": 12, "percentile": {"vol_reduction": 0.0, "drawdown_reduction": 0.0, "sharpe_change": 0.0}},
  "warnings": [{"level": "warn", "code": "FEW_TRADES", "message": "..."}],
  "headline": "helped | no_clear_difference | hurt | inconclusive"
}
```

**Narrator:**
- `narrator.narrate(analysis, question) -> str` where `question` is one of the presets in section 6.
- Implementations: `TemplateNarrator` (core), `LLMNarrator` (stretch). Same interface, swappable.
- LLM prompt rules: receive only the JSON; may not state any number not in the JSON; may not use the forbidden words in `verify.py` (for example "proves," "guaranteed," "will," "should buy"); no advice; must mention warnings present in the JSON.

**Verifier:**
- `verify.verify_numbers(text, analysis) -> dict(checked: int, matched: int, unmatched: list[str])`
- Extracts numeric tokens from the text, ignoring dates and years that appear in `data` or the period fields. A token matches if it equals a JSON value in an allowed format (decimal, percent, rounded to the displayed precision). Any unmatched number fails the check.
- `verify.check_language(text) -> list[str]` returns forbidden words and advice phrasing found.
- A narrative is shown only if `unmatched` is empty and `check_language` returns nothing.

**Badge wording (constants in config.py):**
- Pass: "Number-checked: every number in this explanation was checked against the calculations below (N of N matched)."
- Fallback: "The AI explanation did not pass the number check, so a standard template explanation is shown."
- Cached: "Showing a saved example from [date]. Live data was not used."

## 5. Stage gates (a stage is done only when its gate passes)

Integrate one stage at a time. Stages 1-3 are pure functions on simulated data and need no network.

| # | Stage | Gate | Status |
|---|---|---|---|
| 1 | GARCH math | Fit recovers simulated parameters within stated tolerance; forecast at t is the forecast for t+1 (alignment test); weights respect the leverage cap | [ ] |
| 2 | Backtest engine | Toy cases: constant position earns the asset return, zero signal earns zero, one trade costs exactly the bps set | [ ] |
| 3 | Guards | Truncation test passes for the GARCH signal; each warning fires on a crafted case and stays quiet on a clean one | [ ] |
| 4 | Data layer | extract + clean + cache work for one ticker and the universe; offline fixture exists; `validate_prices` tests pass; friendly errors for bad tickers | [ ] |
| 5 | Live swap + universe | Pipeline runs on real data with Stages 1-3 tests still passing; universe long-format table and percentiles produced | [ ] |
| 6 | Narrator + verifier | Template narrator output passes the verifier for all presets; adversarial tests: an injected unverified number fails, advice language fails, "proves" fails | [ ] |
| 7 | App + API | App shows the same numbers as the notebooks; API returns the same JSON the narrator reads; cached sample loads with no key and no network | [ ] |
| 8 | LLM adapter (stretch) | LLMNarrator passes the same tests as the template narrator through the verifier; provider comparison documented | [ ] |

If Stage 5 breaks, the cause is in the data layer because Stages 1-3 passed on simulated data.

## 6. Preset questions (the only supported inputs)

1. "How risky is this ticker?" (risk section; realized volatility, GARCH forecast, plain explanation)
2. "Would volatility targeting have helped?" (strategy section; train vs test; headline; peers)
3. "Can I trust this result?" (warnings, windows, limits, what was and was not checked)
4. "Explain this simply." (plain-language summary and glossary)

## 7. Handoff protocol

At the end of every working session, the agent adds an entry to LOG.md:
- Date and agent name
- Files changed
- Test results (paste the output)
- Assumptions made
- Open problems and what you could not finish
- Suggested next step

The executive reads LOG.md, runs the tests itself, and opens the saved parquet files before accepting a stage. Every stage saves its output to `data/` so failures can be located by finding the first checkpoint that looks wrong.

## 8. Debugging protocol

1. Reproduce on a tiny fixed dataset.
2. Open the checkpoint files after each stage; find the first one that is wrong.
3. Check the logs (stage name, row counts, date range) and contract errors.
4. Write a failing test, then fix it.
5. Record the bug in LOG.md.

Symptom guide:
- Wrong on real data, right on simulated: data cleaning or alignment.
- Wrong on simulated too: model or backtest logic.
- Great result that vanishes with a one-day shift: look-ahead.
- Works in the notebook, fails in src: hidden notebook state or run order.
- App shows stale numbers: caching.
- Narrative fails the verifier: check number formatting (percent vs decimal, rounding) before blaming the narrator.

## 9. Warnings the app must show (thresholds live in config.py; they are rules of thumb)

- Every backtest result is labeled "In sample" or "Out of sample," with the plain-language line "Tested on data the model had not seen." Training and test windows are shaded and the split dates are stated.
- Net Sharpe above 3: "Unusually high result. Check for look-ahead, overfitting, or unrealistic costs."
- Fewer than 10 trades or rebalances: "Few trades. This result is statistically weak."
- Fewer than 252 days of history: "Short history."
- Cost set to 0: "No transaction costs applied."
- GARCH fit did not converge or persistence is at the boundary: "The volatility model fit poorly for this ticker."
- Null result banner when `headline` is `no_clear_difference` or `hurt`: "We did not find evidence that volatility targeting helped for this ticker."
- Trial counter: "You have tried N settings on this window. Results found by searching are likely overstated."
- Always visible under results: "Backtests use historical data and are not predictions or advice."
- Stretch: holdout result locked until the user clicks "Evaluate on holdout."

## 10. Schedule and cut line (today is 12/1; project due 12/10-12/15 per registrar; Exam 2 is 12/8; A8 due 12/11)

- 12/1 evening: one test API call for a candidate provider (SPY daily); record terms, rate limits, key needs. This sets the universe size.
- 12/2: Stage 1 (GARCH) tests, then code written by the student
- 12/3: office hours 11:00-12:30 (Hinds 314) or email: does a model-focused project with an LLM narrator fit the rubric, and what counts as a technique?
- 12/3-12/4: Stages 2-3
- 12/5: Stage 4 (data layer)
- 12/6-12/7: Stage 5 (live swap + universe). Start narrator tests.
- 12/8: Exam 2, light work only
- 12/9: Stage 6 (narrator + verifier)
- 12/10+: Stage 7 (app + API + cached sample), demo rehearsal, README, write-up, AI disclosure
- Stage 8 (LLM adapter) only if everything above is done.

**Cut order if behind:** (1) LLM adapter, (2) FastAPI endpoint, (3) shrink the universe to 8 tickers, (4) holdout lock and trial counter, (5) peer percentiles. Never cut: Stages 1-3, the data layer, the verifier, the cached demo, the warnings.

## 11. Course technique map (for the write-up and the rubric)

| Technique from the syllabus | Where it is used |
|---|---|
| Python functions, modules, import, testing | src/ modules, pytest |
| requests, caching, error handling, API keys | extract.py; LLM adapter (stretch) |
| pandas I/O (parquet, json, csv) | data/ checkpoints |
| pandas merge/concat | aligning tickers; joining results |
| apply, iterations, lambdas | rolling forecasts, per-ticker batch |
| groupby, pivot, melt | universe.py long format -> pivot, percentiles |
| String and date handling | verify.py number extraction; slice_asof |
| FastAPI | api.py `/analyze/{ticker}` |
| Streamlit | app.py |
| Visualization (Plotly, seaborn) | charts, peer heatmap |
| LLM API (unit 4-3) | LLMNarrator (stretch) |
| Evaluate APIs/modules for suitability (learning objective 3) | data provider comparison; LLM provider comparison (stretch) |
| Web scraping (Playwright) | not used; optional stretch if time allows |

## 12. Changes in Revision 2

- Reframed from three separate models into one ticker-first analysis with a single stated question.
- GARCH volatility targeting is the core model; Black-Scholes/Monte Carlo and OU pairs are stretch.
- Added a small ticker universe and peer comparison (groupby, pivot, melt).
- Added the narrator, the verifier, the computed headline, and the forbidden-language check.
- Renamed "self-auditing" to "number-checked," with plain badge wording.
- Presets only; no free-text routing.
- Added cached sample outputs so the demo works with no key and no network.
- Agents reduced to an executive, one builder hat at a time, and a reviewer (see AGENTS.md).
- Stage 1 changed from Black-Scholes/Monte Carlo to GARCH.

## 13. Open decisions (executive resolves and records in LOG.md)

1. Data provider (after checking current terms, limits, key needs).
2. LLM key: available or not? If not, the LLM adapter stays a stretch behind the template narrator.
3. Universe size (set by the API test).
4. Professor's answer on rubric fit.

## 14. Acceptance rule

No stage is accepted until the student can explain its test and its main function without looking at it. AI use is disclosed in LOG.md: which agent, what it did, and what the student changed or checked. The runtime LLM (if used) is also disclosed: provider, model, what it is allowed to see, and how its output is checked.
