# LOG.md — handoffs, bugs, and AI-use disclosure

Newest entries at the top. Every agent adds an entry at the end of every session. This file doubles as the AI-use disclosure required by the course: it records which agent did what and what the student checked or changed.

## Entry template

```
### YYYY-MM-DD HH:MM — [AGENT] — [stage]
Files changed:
Test output (paste):
Assumptions:
Open problems:
Next step:
Student check: [what the student read, ran, or explained back] / [what the student changed]
```

## Bug log

| Date | Symptom | Layer where it was found | Root cause | Test added |
|---|---|---|---|---|

## Decisions log

| Date | Decision | Reason | Who decided |
|---|---|---|---|
| 2026-12-01 | Reframe to ticker-first analysis with one stated question | Two Council reviews found a model zoo with no single question and no clear "AI" component | Student with executive |
| 2026-12-01 | GARCH is core; Black-Scholes/Monte Carlo and OU are stretch | The rubric grades the pipeline and course techniques, not model count | Student with executive |
| 2026-12-01 | Presets only, no free-text routing | Scope and failure risk | Student with executive |
| 2026-12-01 | Narrator starts as a template; LLM is a stretch behind the same interface | LLM key and budget unresolved; demo must work offline | Student with executive |
| pending | Data provider | Needs API test and review of current terms, limits, key needs | Executive |
| pending | Universe size | Depends on API limits | Executive |
| pending | LLM key available? | Student to answer | Student |
| pending | Rubric fit | Ask professor 12/3 (office hours 11:00-12:30, Hinds 314, or mafudge@syr.edu) | Student |

## Entries

### 2026-12-01 — EXECUTIVE — setup, Revision 2
Files changed: PROJECT.md rewritten (Revision 2), AGENTS.md rewritten (builder hats, NARRATOR added, default setup), LOG.md updated (decisions log).
Test output: n/a, no code exists yet.
Assumptions: The contracts and the analysis JSON schema are designs, not tested code. Thresholds in section 9 are rules of thumb. The headline rule in config.py is not yet written.
Open problems: Data provider, universe size, LLM key, professor's answer on rubric fit (see decisions log).
Next step: 12/1 evening, one test API call for SPY daily data from a candidate provider; record terms and limits. Then issue the Stage 1 brief (GARCH known-answer tests) to the ANALYSIS hat.
Student check: pending

### 2026-12-01 — EXECUTIVE — setup, Revision 1
Files changed: PROJECT.md, AGENTS.md, LOG.md created.
Test output: n/a
Assumptions: Stages and contracts as written; data provider not chosen.
Open problems: see Revision 2.
Next step: superseded by Revision 2.
Student check: pending
