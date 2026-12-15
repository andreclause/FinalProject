"""
narrator.py — turn an analysis into plain English.

A narrator is anything with `narrate(analysis, question) -> str`. It reads the
analysis dict and nothing else: it never imports a model, never touches prices and
never calculates a number. Every figure it writes is looked up in the analysis and
formatted with fmt.py, which is what lets verify.py check the text afterwards.

`TemplateNarrator` is the built-in, deterministic narrator: no key, no network. A
language-model narrator can be added by writing another class with the same
`narrate` method and passing it to `narrate_checked`; if its text fails the checks
the template is shown instead, with a badge saying so.
"""

from . import fmt
from .settings import (
    BADGE_FALLBACK,
    BADGE_PASS,
    DISCLAIMER,
    HELPED,
    HURT,
    INCONCLUSIVE,
    NO_CLEAR_DIFFERENCE,
    Q_HELPED,
    Q_RISK,
    Q_SIMPLE,
    Q_TRUST,
    UNSEEN,
)
from .verify import verify_narrative

VERDICT_WORDS = {
    HELPED: "Volatility targeting helped here: a steadier ride without giving up "
            "risk-adjusted return or drawing down more.",
    NO_CLEAR_DIFFERENCE: "Volatility targeting made no clear difference here.",
    HURT: "Volatility targeting hurt here: risk-adjusted return fell clearly, or the "
          "worst fall got clearly deeper.",
    INCONCLUSIVE: "This test is inconclusive: the evidence is too thin to call.",
}


class TemplateNarrator:
    """Fills fixed sentences with numbers from the analysis. Deterministic."""

    name = "template"

    def narrate(self, analysis: dict, question: str) -> str:
        """The explanation for `question`, always ending with cautions and the
        disclaimer."""
        writers = {Q_RISK: self._risk, Q_HELPED: self._helped,
                   Q_TRUST: self._trust, Q_SIMPLE: self._simple}
        body = writers.get(question, self._helped)(analysis)
        return "\n\n".join([body, self._cautions(analysis), DISCLAIMER])

    def _risk(self, a: dict) -> str:
        """How risky the ticker has been and is forecast to be."""
        risk, g = a["risk"], a["risk"]["garch"]
        return (
            f"{a['ticker']} has moved about {fmt.pct(risk['realized_ann_vol'])} a "
            f"year over its whole history ({a['data']['start']} to "
            f"{a['data']['end']}) and about {fmt.pct(risk['recent_ann_vol'])} a "
            f"year over the most recent {a['settings']['rolling_window_days']} "
            f"trading days. The volatility model forecasts about "
            f"{fmt.pct(risk['forecast_ann_vol_next_day'])} a year for the next "
            f"trading day. Its persistence is {fmt.dec3(g['persistence'])}: the "
            "closer to one, the longer calm and stormy spells last.")

    def _helped(self, a: dict) -> str:
        """The verdict, with the test-window numbers behind it."""
        test, window = a["results"]["test"], a["windows"]["test"]
        s, b, c = test["strategy"], test["buy_hold"], test["change"]
        steady, gain = "", c["vol_stability_gain"]
        if gain is not None:
            steady = (f" Its rolling volatility varied {fmt.pct(abs(gain))} "
                      f"{'less' if gain >= 0 else 'more'} than holding it.")
        return (
            f"{VERDICT_WORDS[a['headline']]} {UNSEEN} The unseen window runs "
            f"{window['start']} to {window['end']} "
            f"({fmt.whole(window['n_days'])} days), after costs of "
            f"{fmt.plain(a['settings']['cost_bps'])} basis points per trade.\n\n"
            f"Sharpe ratio: {fmt.dec2(s['sharpe'])} for the strategy against "
            f"{fmt.dec2(b['sharpe'])} for holding "
            f"(a change of {fmt.signed(c['sharpe_change'])}). Worst fall: "
            f"{fmt.pct(s['max_drawdown'])} against {fmt.pct(b['max_drawdown'])}. "
            f"Volatility: {fmt.pct(s['ann_vol'])} against "
            f"{fmt.pct(b['ann_vol'])}.{steady}" + self._peers(a))

    def _peers(self, a: dict) -> str:
        """One sentence on where the ticker stands among its peers, if known."""
        peers = a.get("peers")
        if not peers or "sharpe_change" not in peers["percentile"]:
            return ""
        beaten = fmt.pct0(peers["percentile"]["sharpe_change"])
        return (f"\n\nAmong {fmt.whole(peers['n'])} tickers tested the same way, "
                f"its Sharpe change beat {beaten} of the others.")

    def _trust(self, a: dict) -> str:
        """How far to trust the result."""
        g = a["guards"]
        passed = ("passed" if g["truncation_passed"] else "FAILED")
        return (
            f"How far to trust this: the model was fitted only on days up to "
            f"{a['windows']['train']['end']} and then frozen. The look-ahead test "
            f"{passed}: with all data after {g['truncation_cut_date']} removed, the "
            "positions on earlier days did not change. "
            f"This is session trial number {fmt.whole(a['trials'])}: the more "
            "tickers and settings you try, the more likely one looks good by luck. "
            f"The unseen window is {fmt.whole(a['windows']['test']['n_days'])} days "
            "long. A backtest shows what would have happened, not what will.")

    def _simple(self, a: dict) -> str:
        """The plain-words version."""
        return (
            f"The idea: when the price has been jumpy, hold less of {a['ticker']}; "
            "when it has been calm, hold more, so the ride stays about the same. "
            f"{VERDICT_WORDS[a['headline']]} That is judged on days the model had "
            "not seen, after trading costs.")

    def _cautions(self, a: dict) -> str:
        """Every warning, word for word, or a line saying there were none."""
        if not a["warnings"]:
            return "Cautions: none of the automatic warnings fired."
        lines = [f"- {w['message']}" for w in a["warnings"]]
        return "Cautions:\n" + "\n".join(lines)


def narrate_checked(analysis: dict, question: str, narrators: list | None = None):
    """Run narrators in order and show the first text that passes verification.

    Returns {"text", "badge", "fallback" (bool), "verification", "narrator"}. If no
    narrator is given, or none passes, the template is used. A narrator that raises
    an error counts as a failed one.
    """
    for narrator in narrators or []:
        try:
            text = narrator.narrate(analysis, question)
        except Exception:
            continue
        check = verify_narrative(text, analysis)
        if check["ok"]:
            return _packed(text, check, False, getattr(narrator, "name", "custom"))
    template = TemplateNarrator()
    text = template.narrate(analysis, question)
    check = verify_narrative(text, analysis)
    return _packed(text, check, bool(narrators), template.name)


def _packed(text: str, check: dict, fallback: bool, name: str) -> dict:
    """Bundle a narrative with its badge text."""
    if fallback:
        badge = BADGE_FALLBACK
    else:
        badge = BADGE_PASS.format(matched=check["numbers"]["matched"],
                                  checked=check["numbers"]["checked"])
    return {"text": text, "badge": badge, "fallback": fallback,
            "verification": check, "narrator": name}


def checked(text: str, analysis: dict) -> dict:
    """Verify a template explanation for the options, pairs or fundamentals tab."""
    return _packed(text, verify_narrative(text, analysis), False, "template")


def _cautions_for(a: dict) -> str:
    """The same cautions block, for any analysis with a warnings list."""
    return TemplateNarrator()._cautions(a)


def narrate_options(a: dict) -> str:
    """Plain-English summary of an option-pricing analysis."""
    bs, mc, other = a["black_scholes"], a["monte_carlo"], a["black_scholes_realized"]
    agree = ("lands inside" if a["bs_inside_ci"] else "falls OUTSIDE")
    return "\n\n".join([
        f"A {a['kind']} on {a['ticker']} with a strike of {fmt.money(a['strike'])} "
        f"({fmt.pct0(a['strike_pct'])} of today's {fmt.money(a['spot'])}) and "
        f"{fmt.whole(a['days'])} days to expiry. Volatility used: "
        f"{fmt.pct(a['sigma'])} a year, from the {a['sigma_source']}; the risk-free "
        f"rate is an assumed {fmt.pct(a['rate'])}.",
        f"Black-Scholes price: {fmt.money(bs['price'])} (delta "
        f"{fmt.dec2(bs['delta'])}). Monte Carlo with "
        f"{fmt.whole(mc['n_paths'])} simulated prices: {fmt.money(mc['price'])}, "
        f"{fmt.pct0(a['confidence'])} interval {fmt.money(mc['ci_low'])} to "
        f"{fmt.money(mc['ci_high'])}. The Black-Scholes price {agree} that "
        "interval, which is the check that both are coded correctly. Put-call "
        f"parity is off by {fmt.money(abs(a['parity_gap']))}.",
        f"With the past year's volatility ({fmt.pct(a['realized_vol'])}) instead, "
        f"the same option is worth {fmt.money(other['price'])}: the volatility "
        "forecast is the input that matters most.",
        _cautions_for(a),
        "These are model prices (constant volatility, lognormal prices, no "
        "dividends), not market quotes, and not advice.",
    ])


PAIR_WORDS = {
    "worked": "Trading this pair's gap worked on the unseen window, after costs.",
    "weak": "Trading this pair's gap made a little on the unseen window, but not "
            "convincingly.",
    "did_not_work": "Trading this pair's gap lost money on the unseen window, after "
                    "costs.",
    "inconclusive": "This pair test is inconclusive: there is no reliable gap to "
                    "trade.",
}


def narrate_pairs(a: dict) -> str:
    """Plain-English summary of a pairs analysis."""
    eg, ou, test = a["cointegration"], a["ou"], a["results"]["test"]
    first, second = a["pair"]
    passed = "passed" if eg["cointegrated"] else "did not pass"
    reverts = ("" if not ou["valid"] else
               f" Gaps closed with a half-life of {fmt.dec1(ou['half_life'])} days.")
    held = "held" if a["test_check"]["held"] else "did NOT hold"
    return "\n\n".join([
        f"{PAIR_WORDS[a['headline']]} {UNSEEN}",
        f"On the training window (to {a['windows']['train_end']}) {first} moved "
        f"about {fmt.dec2(eg['beta'])} times as much as {second} in log terms. The "
        f"spread {passed} the Engle-Granger test (statistic "
        f"{fmt.dec2(eg['adf_stat'])}, 5% critical value "
        f"{fmt.dec2(eg['critical']['5%'])}).{reverts}",
        f"On the unseen window, which starts {a['windows']['test_start']}, the "
        f"relationship {held} (statistic {fmt.dec2(a['test_check']['df_stat'])}, "
        f"5% critical value {fmt.dec2(a['test_check']['critical']['5%'])}). The "
        f"strategy's Sharpe ratio was {fmt.dec2(test['sharpe'])}, total return "
        f"{fmt.pct(test['total_return'])}, worst fall "
        f"{fmt.pct(test['max_drawdown'])}. Position changes: "
        f"{fmt.whole(test['n_trades'])}.",
        _cautions_for(a), DISCLAIMER,
    ])


def narrate_fundamentals(a: dict) -> str:
    """Plain-English summary of a fundamentals analysis (figures in $ millions)."""
    x = a["latest"]

    def say(key, style):
        """A ratio, or 'not available'."""
        return "not available" if x.get(key) is None else style(x[key])

    def millions(key):
        """A line item in $ millions, or 'not available'."""
        value = x.get(key)
        return "not available" if value is None else f"${fmt.whole(value)} million"

    return "\n\n".join([
        f"{a['company']}, {x['fiscal_year']} (from its annual 10-K filing): revenue "
        f"{millions('revenue')}, net income {millions('net_income')}, operating "
        f"cash flow {millions('operating_cash_flow')}.",
        f"Net margin {say('net_margin', fmt.pct)}, return on equity "
        f"{say('return_on_equity', fmt.pct)}, liabilities "
        f"{say('liabilities_to_assets', fmt.pct)} of assets.",
        f"Earnings quality: operating cash flow was "
        f"{say('cash_conversion', fmt.pct)} of net income, and the accruals ratio "
        f"was {say('accruals_ratio', fmt.pct)} of average assets (flags at "
        f"{fmt.pct(a['thresholds']['min_cash_conversion'])} and "
        f"{fmt.pct(a['thresholds']['high_accruals'])}).",
        _cautions_for(a),
        "Figures are as reported, not adjusted. A flag is a reason to read the "
        "notes to the financial statements, not a verdict.",
    ])
