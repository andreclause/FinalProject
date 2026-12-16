"""Smoke tests: do the programs run start to finish without crashing?

They use the made-up files in tests/fixtures/raw and --offline, so they never
call the SEC and work without a .env file.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import pipeline
import sec_client

FIXTURES = Path("tests/fixtures/raw")
DASHBOARD = Path(__file__).resolve().parent.parent / "code" / "dashboard.py"


@pytest.fixture
def cache_dir(tmp_path):
    """A temporary cache folder pre-filled with the sample SEC files."""
    shutil.copytree(FIXTURES, tmp_path / "raw")
    return tmp_path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "code/pipeline.py", *args],
        capture_output=True, text=True, timeout=120,
    )


def test_pipeline_runs_offline(cache_dir):
    output = cache_dir / "financials.csv"
    # SMPC has no facts file and NOPE is not a real ticker: both are skipped, not fatal
    result = run_cli("SMPA", "SMPB", "SMPC", "NOPE", "--offline",
                     "--cache-dir", str(cache_dir), "--output", str(output))
    assert result.returncode == 0, result.stderr
    assert "Latest fiscal year per company" in result.stdout
    assert "NOPE" in result.stderr and "SMPC" in result.stderr  # warnings were logged

    df = pd.read_csv(output)
    assert set(df["ticker"]) == {"SMPA", "SMPB"}
    assert {"net_margin", "revenue_growth", "health_summary"} <= set(df.columns)


def test_pipeline_fails_cleanly_with_nothing_cached(tmp_path):
    result = run_cli("SMPA", "--offline", "--cache-dir", str(tmp_path), "--output", str(tmp_path / "x.csv"))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr


def test_pipeline_needs_user_agent_to_go_online(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "")
    with pytest.raises(sec_client.MissingUserAgentError):
        pipeline.run_pipeline(["SMPA"], cache_dir=tmp_path, output_csv=tmp_path / "x.csv")


def test_dashboard_runs(cache_dir, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    output = cache_dir / "financials.csv"
    pipeline.run_pipeline(["SMPA", "SMPB"], cache_dir=cache_dir, output_csv=output, offline=True)
    monkeypatch.setenv("FINANCIALS_CSV", str(output))

    app = testing.AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    assert not app.exception
    assert len(app.error) == 0


def test_dashboard_explains_missing_data(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("FINANCIALS_CSV", str(tmp_path / "does_not_exist.csv"))

    app = testing.AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    assert not app.exception
    assert "pipeline.py" in app.error[0].value


def test_dashboard_adds_custom_ticker_control(cache_dir, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    output = cache_dir / "financials.csv"
    pipeline.run_pipeline(["SMPA", "SMPB"], cache_dir=cache_dir, output_csv=output, offline=True)
    monkeypatch.setenv("FINANCIALS_CSV", str(output))

    app = testing.AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    app.text_input(key="custom_ticker").set_value("SMPA")
    app.button(key="load_custom_ticker").click().run()

    assert not app.exception
    assert any("already loaded" in item.value for item in app.info)
