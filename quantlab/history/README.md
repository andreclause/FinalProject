# How this project got here

The syllabus grades the work that led to the final version, not just the final
version. This folder keeps the real record. Two other places hold history too:
`code/explore.py` (the first working version) and the git commit history.

Everything here was produced in conversation with Claude (see the AI use statement
in the main README). The planning documents are kept exactly as they were written;
later decisions changed some of their details, noted below.

## Timeline

**1. Choosing an idea (early December).** Started from the syllabus's project
section. First idea: an earnings-quality screener (accounting background). Moved to
"AI for fintech", then to three quant models I wanted to learn:
GBM + Black-Scholes + Monte Carlo, Ornstein-Uhlenbeck pairs with cointegration, and
GARCH(1,1) volatility targeting. An early UI mockup offered the three models from a
dropdown.

**2. Stress-testing the idea.** Ran the idea past a five-role review (Contrarian,
First Principles, Expansionist, Outsider, Executor), twice. The main criticism: a
"model zoo" with no single question. Result: reframe around one question a user asks
about one ticker, with GARCH volatility targeting as the core and the other models as
stretch goals. Decisions are in `planning/LOG.md`.

**3. Planning the build.** `planning/PROJECT.md` (rules, contracts, stage gates) and
`planning/AGENTS.md` (one role sheet per part, so each part could be built and
tested on its own before being joined up). The plan's main rule: guard against
look-ahead bias structurally (one place shifts positions, one place cuts by date).

**4. Exploratory version (`code/explore.py`).** One file: a loop-based GARCH fit,
positions shifted one day, Sharpe ratios printed. No costs, no guards, no tests.

**5. Production core (December 14).** Refactored into the `quantlab` package:
GARCH fitted by maximum likelihood and checked against simulated data with known
parameters; a backtest with costs; the truncation test for look-ahead; warnings;
peer comparison; a number-checked plain-English narrator; a Streamlit dashboard; a
FastAPI endpoint; tests. Data provider chosen: Tiingo (the LOG's "pending" item).

**6. Checking against the syllabus.** The first build copied the layout of
assignment 08. Re-reading the syllabus found gaps: the pipeline saved no output, the
README lacked an AI use statement, the self-check rubric did not match the real
grading, and the written reflection files were not needed (the reflection is a
video). All fixed.

**7. Extensions.** Added the stretch goals as their own modules and tabs, each with
tests: options pricing fed by the GARCH forecast, pairs trading with
cointegration and an OU fit, and SEC EDGAR fundamentals with earnings-quality
ratios.

## Places the AI got something wrong (and how it was caught)

- A unit test for price validation crashed because the test itself was written
  wrong (a malformed `mask` call); the code under test was fine. Caught by running
  the tests; the test was rewritten.
- Several lines were too long for the course's style rules. Caught by `ruff check`.
- The new tabs' explanations failed the project's own number checker three ways:
  "5%" was written without a matching number in the analysis, the form name "10-K"
  was read as the number 10, and the banned-word list blocked the legitimate phrase
  "risk-free rate". Fixed in `verify.py`, `pairs.py` and the narrator.
- The pairs rule first called a pair "worked" even after its relationship broke on
  the unseen data. Changed so a broken pair can never be called a success.

Add your own: anything you find and fix while reviewing the code belongs here.
