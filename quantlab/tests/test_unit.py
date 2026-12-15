"""Unit tests: each function on tiny hand-made data, so a failure points at one
function. Run with:  pytest tests/test_unit.py"""

import numpy as np
import pandas as pd
import pytest
from helpers import FakeReply, FakeSession, make_prices, make_returns, tiingo_rows

from quantlab import (
    FetchError,
    analyze,
    apply_positions,
    backtest,
    data,
    extract,
    fit_garch11,
    forecast_vol,
    garch,
    guards,
    metrics,
    narrate_checked,
    register_trial,
    simulate_garch,
    truncation_test,
    universe,
    verify,
)
from quantlab.settings import DEFAULT_SETTINGS, HELPED, HURT, INCONCLUSIVE


# --- garch -------------------------------------------------------------------------
def test_garch_recovers_known_parameters():
    """A fit on 5,000 simulated days lands near the truth that made them."""
    fit = fit_garch11(simulate_garch(5000, 2e-6, 0.08, 0.90, seed=1))
    assert fit["converged"]
    assert fit["alpha"] == pytest.approx(0.08, abs=0.03)
    assert fit["beta"] == pytest.approx(0.90, abs=0.04)
    assert fit["persistence"] == pytest.approx(0.98, abs=0.02)


def test_forecast_uses_only_the_past():
    """Changing a later return must not change an earlier forecast."""
    returns = make_returns(300)
    params = fit_garch11(returns)
    base = forecast_vol(returns, params)
    edited = returns.copy()
    edited.iloc[200] = 0.5
    after = forecast_vol(edited, params)
    assert (base.iloc[:200] == after.iloc[:200]).all()
    assert base.iloc[200] != after.iloc[200]


def test_weights_cap_and_floor():
    """Half the target means twice the weight, capped; never negative."""
    daily_target = 0.15 / np.sqrt(252)
    forecast = pd.Series([daily_target * 2, daily_target / 10, daily_target])
    weights = garch.vol_target_weights(forecast, 0.15, 2.0)
    assert weights.tolist() == pytest.approx([0.5, 2.0, 1.0])


def test_rebalance_band_holds_small_moves():
    """Moves inside the band are ignored; a big move is followed."""
    held = garch.apply_rebalance_band(pd.Series([1.0, 1.05, 0.95, 1.5, 1.52]), 0.10)
    assert held.tolist() == [1.0, 1.0, 1.0, 1.5, 1.5]


# --- backtest ----------------------------------------------------------------------
def test_position_is_held_the_next_day():
    """The one shift: a position decided on day t earns day t+1's return."""
    index = pd.bdate_range("2024-01-01", periods=4)
    position = pd.Series([1.0, 0.0, 1.0, 1.0], index=index)
    returns = pd.Series([0.10, 0.20, 0.30, 0.40], index=index)
    frame = apply_positions(position, returns, cost_bps=0, train_end=index[1])
    assert frame["position"].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert frame["gross_return"].tolist() == pytest.approx([0.0, 0.2, 0.0, 0.4])
    assert frame["sample"].tolist() == ["train", "train", "test", "test"]


def test_costs_charge_turnover():
    """Moving 0 -> 1 costs 5 bps; staying put is free."""
    index = pd.bdate_range("2024-01-01", periods=3)
    position = pd.Series([1.0, 1.0, 1.0], index=index)
    returns = pd.Series([0.0, 0.0, 0.0], index=index)
    frame = apply_positions(position, returns, cost_bps=5, train_end=index[0])
    assert frame["cost"].tolist() == pytest.approx([0.0, 0.0005, 0.0])
    assert frame["net_return"].iloc[1] == pytest.approx(-0.0005)


def test_max_drawdown_is_positive_depth():
    """Up 10% then down 50% is a 50% fall."""
    assert backtest.max_drawdown(pd.Series([0.10, -0.50])) == pytest.approx(0.5)


def test_metrics_basic():
    """A constant-sign series gives positive Sharpe and counts trades."""
    returns = pd.Series([0.01, 0.02, 0.0, 0.01] * 30)
    scored = metrics(returns, pd.Series([0.0, 0.5, 0.0, 0.2] * 30))
    assert scored["sharpe"] > 0
    assert scored["n_trades"] == 60
    assert scored["n_days"] == 120


# --- data ----------------------------------------------------------------------------
def test_validate_prices_rejects_bad_tables():
    """Each broken contract is caught with a ValueError."""
    good = make_prices(30).to_frame()
    assert data.validate_prices(good) is good
    holey = good.copy()
    holey.iloc[3, 0] = np.nan
    for bad in (good.iloc[::-1], good.reset_index(drop=True), good * -1, holey):
        with pytest.raises(ValueError):
            data.validate_prices(bad)


def test_slice_asof_includes_the_date_and_copies():
    """Up to and including the date; the original is untouched."""
    series = make_prices(30)
    cut = series.index[10]
    part = data.slice_asof(series, cut)
    assert part.index[-1] == cut
    assert len(series) == 31
    part.iloc[0] = -1
    assert series.iloc[0] != -1


def test_align_prices_drops_missing_dates():
    """Only dates every ticker has are kept."""
    a = make_prices(30)
    b = make_prices(30, seed=2).iloc[3:]
    joined = data.align_prices({"A": a, "B": b})
    assert joined.index[0] == b.index[0]
    assert list(joined.columns) == ["A", "B"]


# --- extract (no network: a fake session) -----------------------------------------
def test_parse_tiingo_uses_adjusted_close():
    """adjClose, dates without time zone, sorted."""
    series = extract.parse_tiingo(tiingo_rows())
    assert series.tolist() == [100.0, 101.5, 99.0]
    assert series.index.tz is None


def test_parse_tiingo_empty_is_a_friendly_error():
    """No rows is a FetchError, not a crash."""
    with pytest.raises(FetchError):
        extract.parse_tiingo([])


@pytest.mark.parametrize("status,word", [(401, "key"), (404, "ticker"),
                                         (429, "limit")])
def test_errors_are_explained(status, word, tmp_path, monkeypatch):
    """HTTP failures turn into plain-words messages."""
    monkeypatch.setattr(extract, "LIVE_DIR", str(tmp_path))
    monkeypatch.setenv("TIINGO_API_KEY", "test-key")
    with pytest.raises(FetchError, match=word):
        extract.fetch_prices("ZZZ", session=FakeSession(FakeReply(status)))


def test_fetch_saves_then_reuses(tmp_path, monkeypatch):
    """The second request for a ticker is answered from disk, not the network."""
    monkeypatch.setattr(extract, "LIVE_DIR", str(tmp_path))
    monkeypatch.setenv("TIINGO_API_KEY", "test-key")
    session = FakeSession()
    first = extract.fetch_prices("SPY", session=session)
    again = extract.fetch_prices("SPY", session=session)
    assert len(session.calls) == 1
    assert first.tolist() == again.tolist()
    assert session.calls[0][1]["headers"]["Authorization"] == "Token test-key"
    assert extract.fetched_on("SPY") is not None


def test_missing_key_message(monkeypatch, tmp_path):
    """No key anywhere gives an instruction, not a KeyError."""
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.setattr("quantlab.settings.REPO_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match=".env"):
        extract.get_api_key()


# --- guards ---------------------------------------------------------------------------
def test_truncation_test_passes_for_a_causal_signal():
    """A signal built from past returns is unchanged by cutting the future."""
    returns = make_returns(200)
    passed, worst = truncation_test(lambda r: r.rolling(10).mean(), returns,
                                    returns.index[120])
    assert passed
    assert worst == 0.0


def test_truncation_test_catches_a_leaky_signal():
    """A signal that peeks at tomorrow's return fails the test."""
    returns = make_returns(200)
    passed, worst = truncation_test(lambda r: r.shift(-1).fillna(0.0), returns,
                                    returns.index[120])
    assert not passed
    assert worst > 0


def test_warning_codes():
    """Each rule of thumb fires on its own trigger."""
    params = {"converged": True, "persistence": 0.95, "alpha": 0.08}
    strategy = {"sharpe": 3.5, "n_trades": 3}
    codes = {w["code"] for w in guards.result_warnings(strategy, params, 0.0, 100, 50)}
    assert {"SHORT_HISTORY", "HIGH_SHARPE", "FEW_TRADES", "ZERO_COST"} <= codes
    poor = dict(params, persistence=0.9995)
    codes = {w["code"] for w in guards.result_warnings(strategy, poor, 5, 2000, 800)}
    assert "FIT_POOR" in codes


def test_register_trial_counts_distinct_pairs():
    """The same pair twice counts once."""
    seen = set()
    assert register_trial(seen, "SPY", {"a": 1}) == 1
    assert register_trial(seen, "spy", {"a": 1}) == 1
    assert register_trial(seen, "SPY", {"a": 2}) == 2


# --- headline -------------------------------------------------------------------------
GOOD = {"converged": True, "persistence": 0.95, "alpha": 0.08}


def _change(sharpe, drawdown, stability):
    return {"sharpe_change": sharpe, "drawdown_reduction": drawdown,
            "vol_stability_gain": stability}


@pytest.mark.parametrize("change,n_test,expected", [
    (_change(0.0, 0.05, 0.3), 800, HELPED),
    (_change(-0.5, 0.05, 0.3), 800, HURT),
    (_change(0.0, -0.10, 0.3), 800, HURT),
    (_change(0.0, 0.05, 0.3), 100, INCONCLUSIVE),
    (_change(0.0, 0.05, None), 800, INCONCLUSIVE),
    (_change(-0.2, 0.05, 0.3), 800, "no_clear_difference"),
])
def test_headline_rules(change, n_test, expected):
    """Thresholds from settings.py decide the verdict."""
    strategy = {"n_trades": 40}
    assert analyze.headline_for(change, strategy, n_test, GOOD) == expected


# --- analysis, universe, narrator, verifier ------------------------------------------
@pytest.fixture(scope="module")
def analysis():
    """One full analysis of a simulated ticker."""
    return analyze.analyze_ticker(make_prices(), "SIM-T", DEFAULT_SETTINGS,
                                  {"source": "sample", "simulated": True})


def test_analysis_is_json_safe_and_complete(analysis):
    """Round-trips through JSON; has the planned keys."""
    import json
    assert json.loads(json.dumps(analysis)) == analysis
    assert {"ticker", "data", "settings", "windows", "risk", "results", "guards",
            "warnings", "headline", "trials"} <= set(analysis)
    assert analysis["windows"]["train"]["end"] < analysis["windows"]["test"]["start"]
    assert analysis["guards"]["truncation_passed"]


def test_training_window_does_not_move_when_data_is_cut():
    """The split is a date, so cutting the end does not change what was trained on."""
    prices = make_prices()
    full = analyze.prepare(prices)
    cut = analyze.prepare(prices.iloc[:1300], train_end=full["train_end"])
    assert cut["params"]["alpha"] == full["params"]["alpha"]


def test_buy_hold_is_untouched_by_costs():
    """Costs only reduce the strategy; the benchmark pays none."""
    prepared = analyze.prepare(make_prices())
    _, cheap = analyze.run_backtest(prepared, {**DEFAULT_SETTINGS, "cost_bps": 0})
    _, dear = analyze.run_backtest(prepared, {**DEFAULT_SETTINGS, "cost_bps": 50})
    assert cheap["test"]["buy_hold"] == dear["test"]["buy_hold"]
    assert dear["test"]["strategy"]["total_return"] < cheap["test"]["strategy"][
        "total_return"]


def test_peer_percentile_counts_others(tmp_path):
    """Percentile is the share of the OTHER tickers beaten."""
    table = pd.DataFrame({
        "ticker": ["A", "B", "C"] * 3,
        "metric": ["sharpe_change"] * 3 + ["drawdown_reduction"] * 3
                  + ["vol_stability_gain"] * 3,
        "value": [0.1, 0.2, 0.3] * 3, "sample": "test"})
    summary = universe.peer_summary(table, "C")
    assert summary["n"] == 3
    assert summary["percentile"]["sharpe_change"] == 1.0
    assert universe.peer_summary(table, "A")["percentile"]["sharpe_change"] == 0.0
    assert universe.peer_summary(table, "ZZZ") is None


def test_template_narrator_passes_verification_for_every_question(analysis):
    """The built-in narrator always produces text that passes its own checks."""
    from quantlab.settings import PRESETS
    for question in PRESETS:
        said = narrate_checked(analysis, question)
        assert said["verification"]["ok"], said["verification"]
        assert not said["fallback"]


class InventedNumber:
    """A narrator that makes up a figure."""

    def narrate(self, analysis, question):
        """Text with a number that is not in the analysis."""
        return "The strategy returned 41.7% last year."


class Overclaim:
    """A narrator that says 'proves'."""

    def narrate(self, analysis, question):
        """Forbidden language."""
        return "This proves the strategy works."


class DropsWarnings:
    """A narrator that omits the warnings."""

    def narrate(self, analysis, question):
        """No warnings, no numbers."""
        return "All is well."


def test_bad_narrators_fall_back_to_the_template(analysis):
    """Invented numbers, overclaiming and missing warnings are all caught."""
    with_warning = dict(analysis, warnings=[
        {"level": "caution", "code": "X", "message": "Be careful here."}])
    for bad in (InventedNumber(), Overclaim()):
        said = narrate_checked(analysis, "Explain this simply.", [bad])
        assert said["fallback"]
        assert said["narrator"] == "template"
    said = narrate_checked(with_warning, "Explain this simply.", [DropsWarnings()])
    assert said["fallback"]


def test_verifier_flags_each_problem(analysis):
    """The three checks report separately."""
    assert not verify.verify_numbers("It rose 41.7%.", analysis)["ok"]
    assert verify.check_language("This guarantee is certain to win.")
    assert verify.check_language("buy-and-hold is the benchmark") == []
    assert not verify.verify_numbers("On 1999-01-01 it rose.", analysis)["ok"]


def test_a_crashing_narrator_counts_as_failed(analysis):
    """An exception inside a narrator never reaches the user."""
    class Broken:
        """Raises."""

        def narrate(self, analysis, question):
            """Always fails."""
            raise RuntimeError("down")

    assert narrate_checked(analysis, "Explain this simply.", [Broken()])["fallback"]


# --- options pricing -------------------------------------------------------------------
from quantlab import options as opt  # noqa: E402
from quantlab.garch import term_vol  # noqa: E402


def test_black_scholes_textbook_values():
    """The classic example: S=K=100, one year, r=5%, vol 20%."""
    assert opt.black_scholes(100, 100, 1, 0.05, 0.2)["price"] == pytest.approx(
        10.4506, abs=1e-4)
    assert opt.black_scholes(100, 100, 1, 0.05, 0.2, "put")["price"] == pytest.approx(
        5.5735, abs=1e-4)


def test_put_call_parity_holds_for_black_scholes():
    """call - put = S - K exp(-rT), to rounding error."""
    call = opt.black_scholes(100, 95, 0.5, 0.03, 0.3)["price"]
    put = opt.black_scholes(100, 95, 0.5, 0.03, 0.3, "put")["price"]
    assert abs(opt.parity_gap(call, put, 100, 95, 0.5, 0.03)) < 1e-10


def test_monte_carlo_lands_on_black_scholes():
    """With many paths the formula price is inside the simulation's interval."""
    exact = opt.black_scholes(100, 110, 0.5, 0.04, 0.25)["price"]
    simulated = opt.monte_carlo_price(100, 110, 0.5, 0.04, 0.25, "call", 200_000, 3)
    assert simulated["ci_low"] <= exact <= simulated["ci_high"]


def test_monte_carlo_error_shrinks_with_more_paths():
    """100x the paths gives about a tenth of the standard error."""
    small = opt.monte_carlo_price(100, 100, 1, 0.04, 0.2, "put", 2_000, 1)
    big = opt.monte_carlo_price(100, 100, 1, 0.04, 0.2, "put", 200_000, 1)
    assert big["stderr"] < small["stderr"] / 5


def test_gbm_paths_start_at_spot_and_grow_at_the_drift():
    """Every path starts at S0; the average ending price is S0 exp(mu T)."""
    paths = opt.simulate_gbm(100, 0.1, 0.2, 1, 252, 20_000, seed=1)
    assert paths.shape == (20_000, 253)
    assert (paths[:, 0] == 100).all()
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.1), rel=0.01)


def test_term_vol_moves_from_tomorrow_toward_the_long_run():
    """One day ahead is tomorrow's forecast; far ahead is the long-run level."""
    params = {"omega": 2e-6, "alpha": 0.08, "beta": 0.90, "persistence": 0.98}
    assert term_vol(0.02, params, 1) == pytest.approx(0.02 * np.sqrt(252))
    assert term_vol(0.02, params, 5000) == pytest.approx(
        np.sqrt(1e-4 * 252), rel=0.02)


# --- pairs trading ----------------------------------------------------------------------
from quantlab import pairs  # noqa: E402
from quantlab.settings import DF_CRITICAL  # noqa: E402


def test_adf_separates_noise_from_a_random_walk():
    """White noise reverts (very negative); a random walk does not."""
    noise = np.random.default_rng(0).standard_normal(1000)
    assert pairs.adf_stat(noise) < DF_CRITICAL["1%"]
    assert pairs.adf_stat(np.cumsum(noise)) > DF_CRITICAL["5%"]


def test_engle_granger_finds_a_built_in_relationship():
    """A = 0.9 B + mean-reverting noise is cointegrated; an unrelated walk is not."""
    rng = np.random.default_rng(4)
    log_b = pd.Series(np.cumsum(rng.normal(0, 0.01, 1500)))
    log_a = 0.9 * log_b + pairs.simulate_ou(1500, np.log(2) / 8, 0, 0.03, seed=1)
    found = pairs.engle_granger(log_a, log_b)
    assert found["cointegrated"]
    assert found["beta"] == pytest.approx(0.9, abs=0.1)
    unrelated = pd.Series(np.cumsum(rng.normal(0, 0.01, 1500)))
    assert not pairs.engle_granger(unrelated, log_b)["cointegrated"]


def test_ou_fit_recovers_known_parameters():
    """5,000 days of a known OU process: half-life 10 days, mean 0.5, sd 0.04."""
    path = pd.Series(pairs.simulate_ou(5000, np.log(2) / 10, 0.5, 0.04, seed=2))
    fit = pairs.fit_ou(path)
    assert fit["valid"]
    assert fit["half_life"] == pytest.approx(10, abs=2)
    assert fit["mean"] == pytest.approx(0.5, abs=0.01)
    assert fit["sd"] == pytest.approx(0.04, rel=0.1)


def test_zscore_positions_open_hold_and_close():
    """Sell above +2, hold until inside 0.5, buy below -2."""
    z = pd.Series([0.0, 2.5, 1.0, 0.3, -2.4, -1.0, -0.2, 0.0])
    assert pairs.zscore_positions(z, 2.0, 0.5).tolist() == [
        0, -1, -1, 0, 1, 1, 0, 0]


@pytest.mark.parametrize("sharpe,total,held,coint,expected", [
    (1.0, 0.05, True, True, "worked"),
    (1.0, 0.05, False, True, "weak"),
    (0.2, 0.01, True, True, "weak"),
    (-0.5, -0.02, True, True, "did_not_work"),
    (1.0, 0.05, True, False, "inconclusive"),
])
def test_pair_headline_rules(sharpe, total, held, coint, expected):
    """A pair that broke apart can never be called a success."""
    test = {"sharpe": sharpe, "total_return": total, "n_trades": 20}
    assert pairs.pair_headline(test, 600, coint, True, held) == expected


# --- SEC fundamentals --------------------------------------------------------------------
from helpers import SecSession, small_facts  # noqa: E402

from quantlab import fundamentals  # noqa: E402


def test_annual_values_keeps_the_latest_annual_filing():
    """The restated 990 wins over the original 1000; the 10-Q is ignored."""
    revenue = fundamentals.annual_values(
        small_facts(), ["RevenueFromContractWithCustomerExcludingAssessedTax"], False)
    assert revenue.tolist() == [990_000_000]


def test_annual_values_falls_back_across_tags():
    """Revenue under the old tag in 2022 and the new tag in 2023 joins up."""
    table = fundamentals.annual_table(small_facts())
    assert table["revenue"].tolist() == [800, 990]
    assert table["fiscal_year"].tolist() == ["FY2022", "FY2023"]


def test_ratios_by_hand():
    """2023: NI 100, CFO 60, assets 900 -> 1,100 (average 1,000)."""
    latest = fundamentals.annual_table(small_facts()).iloc[-1]
    assert latest["accruals_ratio"] == pytest.approx(0.04)
    assert latest["cash_conversion"] == pytest.approx(0.6)
    assert latest["net_margin"] == pytest.approx(100 / 990)
    assert latest["return_on_equity"] == pytest.approx(0.2)


def test_earnings_quality_flag():
    """Cash conversion of 60% raises the flag."""
    analysis, _ = fundamentals.analyze_fundamentals(small_facts(), "TINY")
    assert "LOW_CASH_CONVERSION" in {w["code"] for w in analysis["warnings"]}


def test_sec_fetch_identifies_itself_and_saves(tmp_path, monkeypatch):
    """Both requests carry the User-Agent; asking again makes no new request."""
    monkeypatch.setattr(fundamentals, "LIVE_DIR", str(tmp_path))
    monkeypatch.setattr(fundamentals, "SEC_DIR", str(tmp_path / "sec"))
    monkeypatch.setenv("SEC_USER_AGENT", "Test Student test@example.com")
    session = SecSession()
    facts = fundamentals.fetch_company_facts("tiny", session)
    fundamentals.fetch_company_facts("TINY", session)
    assert facts["entityName"] == "Tiny Test Co."
    assert len(session.calls) == 2
    assert "CIK0000001234" in session.calls[1][0]
    assert all(call[1]["headers"]["User-Agent"] for call in session.calls)


def test_a_fund_is_not_a_company(tmp_path, monkeypatch):
    """A ticker the SEC does not list gets a plain-words message."""
    monkeypatch.setattr(fundamentals, "LIVE_DIR", str(tmp_path))
    monkeypatch.setenv("SEC_USER_AGENT", "Test Student test@example.com")
    with pytest.raises(FetchError, match="ETF"):
        fundamentals.lookup_cik("SPY", SecSession())


def test_missing_user_agent_message(monkeypatch, tmp_path):
    """No identity gives an instruction, not a crash."""
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr("quantlab.settings.REPO_ROOT", str(tmp_path))
    from quantlab.settings import get_sec_user_agent
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        get_sec_user_agent()


def test_verifier_ignores_form_names_but_not_invented_numbers():
    """'10-K' is a name; '10' on its own is a number to check."""
    empty = {"warnings": [], "value": 0.5}
    assert verify.verify_numbers("From the 10-K filing, 50.0%.", empty)["ok"]
    assert not verify.verify_numbers("It rose 10 points.", empty)["ok"]
