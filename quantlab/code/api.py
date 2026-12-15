"""
api.py — the same analysis over HTTP.

Run with:  uvicorn api:app --app-dir code --port 28000
Then open  http://localhost:28000/docs

    GET /health
    GET /analyze/{ticker}?source=sample&question=...
    GET /options/{ticker}?strike_pct=1.0&days=30&kind=call
    GET /pairs?first=SIM-P1A&second=SIM-P1B&source=sample
    GET /fundamentals/{ticker}?source=live
"""

from fastapi import FastAPI, HTTPException

import pipeline
from quantlab import FetchError, narrate_checked
from quantlab.narrator import (
    checked,
    narrate_fundamentals,
    narrate_options,
    narrate_pairs,
)
from quantlab.settings import PRESETS, Q_HELPED

app = FastAPI(title="Quant Lab: Ticker Analyst")


@app.get("/health")
def health() -> dict:
    """Is the service up?"""
    return {"status": "ok"}


@app.get("/analyze/{ticker}")
def analyze(ticker: str, source: str = pipeline.SAMPLE, question: str = Q_HELPED,
            target_vol: float = 0.15, max_leverage: float = 2.0,
            cost_bps: float = 5.0) -> dict:
    """The analysis for one ticker, plus its checked explanation."""
    if question not in PRESETS:
        raise HTTPException(422, f"question must be one of {PRESETS}")
    if source not in (pipeline.SAMPLE, pipeline.LIVE):
        raise HTTPException(422, "source must be 'sample' or 'live'")
    bundle = pipeline.build(source)
    if source == pipeline.SAMPLE and ticker.upper() not in bundle["prices"].columns:
        raise HTTPException(404, f"{ticker} is not in the sample universe")
    settings = {"target_vol": target_vol, "max_leverage": max_leverage,
                "cost_bps": cost_bps}
    try:
        parts = pipeline.analyze_for(bundle, ticker.upper(), settings)
    except (FetchError, RuntimeError) as problem:
        raise HTTPException(502, str(problem))
    said = narrate_checked(parts["analysis"], question)
    return {"analysis": parts["analysis"], "explanation": said["text"],
            "badge": said["badge"], "passed_checks": not said["fallback"]}


def _parts(ticker: str, source: str) -> dict:
    """The volatility analysis for one ticker, or an HTTP error."""
    if source not in (pipeline.SAMPLE, pipeline.LIVE):
        raise HTTPException(422, "source must be 'sample' or 'live'")
    bundle = pipeline.build(source)
    if source == pipeline.SAMPLE and ticker.upper() not in bundle["prices"].columns:
        raise HTTPException(404, f"{ticker} is not in the sample universe")
    try:
        return pipeline.analyze_for(bundle, ticker.upper())
    except (FetchError, RuntimeError) as problem:
        raise HTTPException(502, str(problem))


@app.get("/options/{ticker}")
def options(ticker: str, source: str = pipeline.SAMPLE, strike_pct: float = 1.0,
            days: int = 30, kind: str = "call") -> dict:
    """Black-Scholes and Monte Carlo prices from the ticker's volatility forecast."""
    if kind not in ("call", "put") or not 1 <= days <= 3650 or strike_pct <= 0:
        raise HTTPException(422, "kind is call or put; days 1-3650; strike_pct > 0")
    priced = pipeline.options_for(_parts(ticker, source), strike_pct, days, kind)
    said = checked(narrate_options(priced["analysis"]), priced["analysis"])
    return {"analysis": priced["analysis"], "explanation": said["text"]}


@app.get("/pairs")
def pairs(first: str, second: str, source: str = pipeline.SAMPLE,
          cost_bps: float = 5.0) -> dict:
    """The pairs-trading analysis for two tickers."""
    try:
        pair = pipeline.pairs_for(source, first, second, cost_bps)
    except KeyError:
        raise HTTPException(404, "one of those tickers is not in the pairs sample")
    except (FetchError, RuntimeError, ValueError) as problem:
        raise HTTPException(502, str(problem))
    said = checked(narrate_pairs(pair["analysis"]), pair["analysis"])
    return {"analysis": pair["analysis"], "explanation": said["text"]}


@app.get("/fundamentals/{ticker}")
def fundamentals(ticker: str, source: str = pipeline.SAMPLE) -> dict:
    """Annual line items and ratios from SEC filings (sample: a fictional company)."""
    try:
        company = pipeline.fundamentals_for(source, ticker)
    except (FetchError, RuntimeError) as problem:
        raise HTTPException(502, str(problem))
    said = checked(narrate_fundamentals(company["analysis"]), company["analysis"])
    return {"analysis": company["analysis"], "explanation": said["text"]}
