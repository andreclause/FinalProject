"""Pipeline tests: the whole sample through the whole package, then the app.

The Streamlit, Plotly and FastAPI tests skip themselves if those packages are not
installed. Run with:  pytest tests/test_pipeline.py
"""

import os
from pathlib import Path

import pandas as pd
import pytest

import pipeline
from quantlab import load_sample_prices, narrate_checked
from quantlab.charts import (
    close,
    make_exposure_chart,
    make_peer_heatmap,
    make_vol_chart,
)
from quantlab.settings import DEFAULT_SETTINGS, HEADLINES, PRESETS, SAMPLE_PAIRS
from quantlab.universe import heatmap_matrix, summary_by_metric

DASHBOARD = Path(__file__).resolve().parent.parent / "code" / "dashboard.py"
TABS = ("Analysis", "Can you trust this?", "Compared with peers", "Options pricing",
        "Pairs trading", "Fundamentals", "About the data")


@pytest.fixture(scope="module")
def bundle():
    """The sample universe, fitted once for this file."""
    return pipeline.build(pipeline.SAMPLE)


def test_sample_data_is_whole_and_valid():
    """Twelve fictional tickers, about six years, no gaps."""
    prices = load_sample_prices()
    assert prices.shape[1] == 12
    assert all(name.startswith("SIM-") for name in prices.columns)
    assert len(prices) > 1400
    assert not prices.isna().any().any()


def test_every_ticker_analyzes_and_every_explanation_verifies(bundle):
    """No ticker breaks the pipeline; no template text fails its own checks."""
    seen = set()
    for ticker in bundle["prices"].columns:
        analysis = pipeline.analyze_for(bundle, ticker)["analysis"]
        seen.add(analysis["headline"])
        assert analysis["headline"] in HEADLINES
        assert analysis["guards"]["truncation_passed"]
        assert analysis["data"]["simulated"]
        for question in PRESETS:
            assert narrate_checked(analysis, question)["verification"]["ok"]
    assert len(seen) >= 3, "the sample should show more than one kind of verdict"


def test_fit_recovers_the_known_truth_across_the_universe(bundle):
    """Median error of fitted alpha against the parameters that made the data."""
    truth = pd.read_csv("data/universe_sample.csv").set_index("ticker")
    errors = [abs(prepared["params"]["alpha"] - truth.loc[ticker, "alpha"])
              for ticker, prepared in bundle["prepared_map"].items()]
    assert pd.Series(errors).median() < 0.03


def test_costs_lower_the_strategy_result(bundle):
    """More cost never improves the strategy's Sharpe on the unseen window."""
    cheap = pipeline.analyze_for(bundle, "SIM-D", {**DEFAULT_SETTINGS, "cost_bps": 0})
    dear = pipeline.analyze_for(bundle, "SIM-D", {**DEFAULT_SETTINGS, "cost_bps": 40})
    assert (dear["analysis"]["results"]["test"]["strategy"]["sharpe"]
            <= cheap["analysis"]["results"]["test"]["strategy"]["sharpe"])


def test_peer_table_shape(bundle):
    """Long table: 12 tickers x 3 metrics x 2 samples; heatmap is 12 x 3."""
    parts = pipeline.analyze_for(bundle, "SIM-A")
    table = parts["table"]
    assert set(table.columns) == {"ticker", "metric", "value", "sample"}
    assert len(table) == 12 * 3 * 2
    assert heatmap_matrix(table).shape == (12, 3)
    assert len(summary_by_metric(table)) == 3
    assert parts["analysis"]["peers"]["n"] == 12


def test_matplotlib_charts_return_figures(bundle):
    """Charts build and close without error."""
    parts = pipeline.analyze_for(bundle, "SIM-A")
    for fig in (make_exposure_chart(parts["frame"]),
                make_vol_chart(parts["prepared"]),
                make_peer_heatmap(heatmap_matrix(parts["table"]), "SIM-A")):
        assert fig.axes
        close(fig)


def test_plotly_equity_chart(bundle):
    """The equity chart has two lines and a shaded window."""
    pytest.importorskip("plotly")
    from quantlab.charts import make_equity_chart
    parts = pipeline.analyze_for(bundle, "SIM-A")
    fig = make_equity_chart(parts["frame"], parts["prepared"]["returns"])
    assert len(fig.data) == 2
    assert len(fig.layout.shapes) == 1


def test_missing_live_data_gives_no_peers(tmp_path, monkeypatch):
    """With nothing saved, live mode builds an empty universe, not an error."""
    monkeypatch.setattr("quantlab.extract.LIVE_DIR", str(tmp_path))
    live = pipeline.build(pipeline.LIVE)
    assert live["prices"] is None
    assert live["prepared_map"] == {}


def test_options_from_the_volatility_forecast(bundle):
    """Monte Carlo agrees with Black-Scholes; the explanation passes its checks."""
    from quantlab.narrator import checked, narrate_options
    parts = pipeline.analyze_for(bundle, "SIM-A")
    for kind in ("call", "put"):
        option = pipeline.options_for(parts, 1.05, 60, kind)["analysis"]
        assert option["bs_inside_ci"]
        assert abs(option["parity_gap"]) < 1e-9
        assert option["sigma_source"] == "GARCH forecast"
        assert checked(narrate_options(option), option)["verification"]["ok"]


def test_sample_pairs_give_their_known_answers():
    """Tight pair works; the broken pair is flagged and not called a success; the
    unrelated pair is inconclusive. The look-ahead test passes for all three."""
    from quantlab.narrator import checked, narrate_pairs
    results = {}
    for first, second in SAMPLE_PAIRS.values():
        result = pipeline.pairs_for(pipeline.SAMPLE, first, second)["analysis"]
        assert result["guards"]["truncation_passed"]
        assert checked(narrate_pairs(result), result)["verification"]["ok"]
        results[first] = result
    assert results["SIM-P1A"]["headline"] == "worked"
    assert results["SIM-P1A"]["ou"]["half_life"] == pytest.approx(8, abs=3)
    broke = results["SIM-P2A"]
    assert "BROKE_IN_TEST" in {w["code"] for w in broke["warnings"]}
    assert broke["headline"] != "worked"
    assert results["SIM-P3A"]["headline"] == "inconclusive"


def test_fundamentals_sample():
    """The fictional company: restated FY2023 revenue, cash-conversion flag."""
    from quantlab.narrator import checked, narrate_fundamentals
    company = pipeline.fundamentals_for(pipeline.SAMPLE, "EXAMPLE")
    facts, table = company["analysis"], company["table"]
    assert facts["latest"]["fiscal_year"] == "FY2025"
    assert table.loc[table["fiscal_year"] == "FY2023", "revenue"].item() == 1084
    assert "LOW_CASH_CONVERSION" in {w["code"] for w in facts["warnings"]}
    assert checked(narrate_fundamentals(facts), facts)["verification"]["ok"]


def test_outputs_are_saved_for_downstream_use(bundle, tmp_path, monkeypatch):
    """The pipeline writes JSON and CSV files that read back."""
    import json
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", str(tmp_path))
    written = pipeline.save_outputs(bundle)
    names = {os.path.basename(path) for path in written}
    assert {"headlines.csv", "universe_results.csv", "peer_heatmap.csv",
            "analysis_SIM-A.json", "fundamentals.json"} <= names
    assert len([n for n in names if n.startswith("pairs_")]) == 3
    headlines = pipeline.saved_headlines(pipeline.SAMPLE)
    assert len(headlines) == 12
    with open(tmp_path / "sample" / "analysis_SIM-A.json", encoding="utf-8") as h:
        assert json.load(h)["ticker"] == "SIM-A"


def test_committed_outputs_match_the_pipeline(bundle):
    """The files in data/output/sample are current: re-running gives the same
    headlines."""
    saved = pd.read_csv("data/output/sample/headlines.csv")
    fresh = [pipeline.analyze_for(bundle, t)["analysis"]["headline"]
             for t in saved["ticker"]]
    assert saved["headline"].tolist() == fresh


def load_app(**state):
    """Start the dashboard under Streamlit's test runner."""
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(DASHBOARD, default_timeout=60)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def test_dashboard_runs_without_error():
    """The app opens on the sample and shows a verdict and a number-check badge."""
    pytest.importorskip("plotly")
    app = load_app()
    assert not app.exception
    assert len(app.metric) == 3
    assert any("Number-checked" in c.value for c in app.caption)


def test_dashboard_every_question_and_tab():
    """Every preset question and every tab renders without an exception."""
    pytest.importorskip("plotly")
    for question in PRESETS:
        for tab in TABS:
            app = load_app(question=question, tab=tab)
            assert not app.exception, (question, tab)


def test_dashboard_simulated_notice_is_visible():
    """Simulated data is always labeled."""
    pytest.importorskip("plotly")
    app = load_app()
    assert any("simulated" in w.value for w in app.warning)


def test_api_endpoints():
    """/health and /analyze answer; an unknown ticker is a 404."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import api
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    reply = client.get("/analyze/SIM-A").json()
    assert reply["analysis"]["ticker"] == "SIM-A"
    assert reply["passed_checks"]
    assert client.get("/analyze/NOPE").status_code == 404
    assert client.get("/analyze/SIM-A?question=free+text").status_code == 422
    assert client.get("/options/SIM-A?days=60&kind=put").json()["analysis"][
        "bs_inside_ci"]
    assert client.get("/pairs?first=SIM-P1A&second=SIM-P1B").json()["analysis"][
        "headline"] == "worked"
    assert client.get("/fundamentals/EXAMPLE").status_code == 200
