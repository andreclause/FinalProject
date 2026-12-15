"""
dashboard.py — Quant Lab: Ticker Analyst.

Pick a ticker and a question; get a plain-English answer to:

    For this ticker, does volatility-based exposure scaling beat holding it, tested
    on data the model had not seen and after costs, and how far should you trust
    that answer?

Three more tabs use the same data for related questions: what the volatility
forecast is worth as an option, whether two tickers can be traded as a pair, and
what a company's SEC filings say about the quality of its earnings.

This file only ASSEMBLES: all calculation lives in the quantlab package and
pipeline.py. Tabs are lazy (`tab.open`), so only the tab you are looking at runs.

Run with:  streamlit run code/dashboard.py
"""

import json

import streamlit as st

import pipeline
from quantlab import FetchError, narrate_checked, register_trial
from quantlab.charts import (
    close,
    make_convergence_chart,
    make_equity_chart,
    make_exposure_chart,
    make_fundamentals_chart,
    make_pair_equity_chart,
    make_paths_chart,
    make_peer_heatmap,
    make_vol_chart,
    make_zscore_chart,
)
from quantlab.glossary import GLOSSARY
from quantlab.narrator import (
    checked,
    narrate_fundamentals,
    narrate_options,
    narrate_pairs,
)
from quantlab.settings import (
    CACHED_NOTICE,
    DEFAULT_SETTINGS,
    DISCLAIMER,
    HEADLINES,
    HELPED,
    HURT,
    LIVE_PAIR,
    LIVE_UNIVERSE,
    MC_PATHS,
    OPTION_DAYS,
    PAIR_ENTRY_Z,
    PAIR_EXIT_Z,
    PAIR_WORKED,
    PRESETS,
    SAMPLE_PAIRS,
    SEC_NOTICE,
    SIMULATED_NOTICE,
)
from quantlab.universe import heatmap_matrix, summary_by_metric

st.set_page_config(page_title="Quant Lab: Ticker Analyst", layout="wide")
st.title("Quant Lab: Ticker Analyst")
st.caption(DISCLAIMER)

SOURCES = {"Sample (simulated, works offline)": pipeline.SAMPLE,
           "Live (Tiingo, needs a free key)": pipeline.LIVE}
LEVELS = {"serious": st.error, "caution": st.warning, "info": st.info}

# --- Controls -------------------------------------------------------------------
left, middle, right = st.columns(3)
source_label = left.selectbox("Data", list(SOURCES), key="source")
source = SOURCES[source_label]
bundle = pipeline.run(source)

if source == pipeline.SAMPLE:
    ticker = middle.selectbox("Ticker", list(bundle["prices"].columns), key="ticker")
else:
    ticker = middle.text_input("Ticker", value=LIVE_UNIVERSE[0], key="live_ticker")
    ticker = ticker.strip().upper()
question = right.selectbox("Question", PRESETS, key="question")

with st.expander("Strategy settings"):
    target = st.slider("Target volatility (a year)", 0.05, 0.40,
                       DEFAULT_SETTINGS["target_vol"], 0.01, key="target_vol")
    leverage = st.slider("Most you may hold (1.0 = the whole asset)", 1.0, 3.0,
                         DEFAULT_SETTINGS["max_leverage"], 0.5, key="max_leverage")
    cost = st.slider("Trading cost per trade (basis points)", 0.0, 25.0,
                     DEFAULT_SETTINGS["cost_bps"], 0.5, key="cost_bps")
settings = {"target_vol": target, "max_leverage": leverage, "cost_bps": cost}

# --- Analysis ---------------------------------------------------------------------
if not ticker:
    st.info("Type a ticker (a short code such as SPY) to begin.")
    st.stop()

seen = st.session_state.setdefault("seen", set())
trials = register_trial(seen, ticker, settings)
try:
    parts = pipeline.analyze_for(bundle, ticker, settings, trials)
except (FetchError, RuntimeError, KeyError) as problem:
    st.error(f"Could not analyze {ticker}: {problem}")
    st.stop()
analysis, frame, prepared = parts["analysis"], parts["frame"], parts["prepared"]
data = analysis["data"]

if data["simulated"]:
    st.warning(SIMULATED_NOTICE)
elif data["cached"]:
    st.info(CACHED_NOTICE.format(fetched=data["fetched"]))

tab = st.tabs(["Analysis", "Can you trust this?", "Compared with peers",
               "Options pricing", "Pairs trading", "Fundamentals", "About the data"],
              key="tab", on_change="rerun")


def show_warnings(items: list) -> None:
    """Each warning in the colour of its level."""
    for item in items:
        LEVELS[item["level"]](item["message"])


def show_text(said: dict) -> None:
    """A checked explanation and its badge."""
    st.markdown(said["text"])
    st.caption(said["badge"])


def show_figure(fig) -> None:
    """Draw a matplotlib figure, then release it."""
    st.pyplot(fig)
    close(fig)


# --- Tab 1: the answer ------------------------------------------------------------
if tab[0].open:
    with tab[0]:
        verdict = analysis["headline"]
        label = {"helped": "Helped", "no_clear_difference": "No clear difference",
                 "hurt": "Hurt", "inconclusive": "Inconclusive"}[verdict]
        if verdict == HELPED:
            st.success(f"Volatility targeting: {label}")
        elif verdict == HURT:
            st.error(f"Volatility targeting: {label}")
        else:
            st.info(f"Volatility targeting: {label}. A result that is not a win is "
                    "still a result.")
        test = analysis["results"]["test"]
        one, two, three = st.columns(3)
        one.metric("Sharpe (strategy)", f"{test['strategy']['sharpe']:.2f}",
                   f"{test['change']['sharpe_change']:+.2f} vs holding")
        two.metric("Worst fall (strategy)", f"{test['strategy']['max_drawdown']:.1%}",
                   f"{test['change']['drawdown_reduction']:+.1%} vs holding")
        three.metric("Volatility (strategy)", f"{test['strategy']['ann_vol']:.1%}")
        show_text(narrate_checked(analysis, question))
        st.plotly_chart(make_equity_chart(frame, prepared["returns"]),
                        use_container_width=True)
        st.caption("Shaded: the unseen window the verdict is judged on.")
        fig = make_exposure_chart(frame)
        st.pyplot(fig)
        close(fig)

# --- Tab 2: trust -----------------------------------------------------------------
if tab[1].open:
    with tab[1]:
        if not analysis["warnings"]:
            st.success("None of the automatic warnings fired.")
        show_warnings(analysis["warnings"])
        guards = analysis["guards"]
        if guards["truncation_passed"]:
            st.success("Look-ahead test passed: removing data after "
                       f"{guards['truncation_cut_date']} did not change earlier "
                       "positions.")
        st.write(f"Model fitted on days up to {analysis['windows']['train']['end']}, "
                 "then frozen. Session trial number "
                 f"{analysis['trials']}: the more you try, the likelier one looks "
                 "good by luck.")
        fig = make_vol_chart(prepared)
        st.pyplot(fig)
        close(fig)
        with st.expander("Plain-English glossary"):
            for term, meaning in GLOSSARY.items():
                st.markdown(f"**{term}**: {meaning}")

# --- Tab 3: peers -----------------------------------------------------------------
if tab[2].open:
    with tab[2]:
        if parts["table"] is None:
            st.info("No peer set is available. In live mode, peers are the saved "
                    "tickers in the live universe; run `python code/fetch_live.py` "
                    "to save them.")
        else:
            fig = make_peer_heatmap(heatmap_matrix(parts["table"]), highlight=ticker)
            st.pyplot(fig)
            close(fig)
            st.caption("Unseen window. Green is better for every column.")
            st.dataframe(summary_by_metric(parts["table"]), hide_index=True)

# --- Tab 4: options ---------------------------------------------------------------
if tab[3].open:
    with tab[3]:
        st.write("What is this ticker's volatility forecast worth as an option? "
                 "Black-Scholes gives a formula price; Monte Carlo simulates it. "
                 "They must agree, within sampling error.")
        a, b, c, d = st.columns(4)
        strike = a.slider("Strike (share of today's price)", 0.80, 1.20, 1.00, 0.05,
                          key="strike_pct")
        days = b.slider("Days to expiry", 7, 365, OPTION_DAYS, 1, key="days")
        kind = c.radio("Type", ["call", "put"], horizontal=True, key="kind")
        paths = d.selectbox("Simulated prices", [2_000, MC_PATHS, 100_000],
                            index=1, key="n_paths")
        priced = pipeline.options_for(parts, strike, days, kind, paths)
        option = priced["analysis"]
        one, two, three = st.columns(3)
        one.metric("Black-Scholes", f"${option['black_scholes']['price']:,.2f}")
        simulated = option["monte_carlo"]
        margin = simulated["price"] - simulated["ci_low"]
        two.metric("Monte Carlo", f"${simulated['price']:,.2f}",
                   f"± ${margin:,.2f} (95%)", delta_color="off")
        three.metric("Volatility used", f"{option['sigma']:.1%}")
        show_text(checked(narrate_options(option), option))
        show_figure(make_convergence_chart(option["convergence"],
                                           option["black_scholes"]["price"]))
        show_figure(make_paths_chart(priced["paths"], option["strike"]))

# --- Tab 5: pairs -----------------------------------------------------------------
if tab[4].open:
    with tab[4]:
        st.write("Do two tickers move together closely enough that when the gap "
                 "between them stretches, it comes back? Tested on unseen data, "
                 "after costs.")
        if source == pipeline.SAMPLE:
            label = st.selectbox("Pair", list(SAMPLE_PAIRS), key="pair")
            first, second = SAMPLE_PAIRS[label]
        else:
            left_box, right_box = st.columns(2)
            first = left_box.text_input("First ticker", LIVE_PAIR[0], key="pair_a")
            second = right_box.text_input("Second ticker", LIVE_PAIR[1],
                                          key="pair_b")
        enter, leave = st.columns(2)
        entry = enter.slider("Open a trade at z =", 1.0, 3.0, PAIR_ENTRY_Z, 0.25,
                             key="entry_z")
        exit_z = leave.slider("Close it at z =", 0.0, 1.0, PAIR_EXIT_Z, 0.25,
                              key="exit_z")
        try:
            pair = pipeline.pairs_for(source, first.strip(), second.strip(),
                                      settings["cost_bps"], entry, exit_z)
        except (FetchError, RuntimeError, KeyError, ValueError) as problem:
            st.error(f"Could not analyze that pair: {problem}")
        else:
            result = pair["analysis"]
            words = result["headline"].replace("_", " ").capitalize()
            if result["headline"] == PAIR_WORKED:
                st.success(f"Pairs trading: {words}")
            else:
                st.info(f"Pairs trading: {words}")
            test = result["results"]["test"]
            one, two, three = st.columns(3)
            one.metric("Sharpe (unseen)", f"{test['sharpe']:.2f}")
            two.metric("Total return (unseen)", f"{test['total_return']:.1%}")
            half = result["ou"]["half_life"]
            three.metric("Half-life", "n/a" if half is None else f"{half:.1f} days")
            show_text(checked(narrate_pairs(result), result))
            show_figure(make_zscore_chart(pair["frame"], entry, exit_z))
            show_figure(make_pair_equity_chart(pair["frame"]))

# --- Tab 6: fundamentals ----------------------------------------------------------
if tab[5].open:
    with tab[5]:
        st.write("What the company reported in its annual 10-K filings, and "
                 "whether its earnings turned into cash.")
        if source == pipeline.SAMPLE:
            st.warning(SEC_NOTICE)
        try:
            company = pipeline.fundamentals_for(source, ticker)
        except (FetchError, RuntimeError) as problem:
            st.error(str(problem))
        else:
            facts, table = company["analysis"], company["table"]
            latest = facts["latest"]
            one, two, three = st.columns(3)
            for box, name, key in ((one, "Net margin", "net_margin"),
                                   (two, "Cash conversion", "cash_conversion"),
                                   (three, "Accruals ratio", "accruals_ratio")):
                value = latest.get(key)
                box.metric(name, "n/a" if value is None else f"{value:.1%}")
            show_text(checked(narrate_fundamentals(facts), facts))
            show_figure(make_fundamentals_chart(table))
            st.dataframe(table.round(3), hide_index=True)

# --- Tab 7: data ------------------------------------------------------------------
if tab[6].open:
    with tab[6]:
        st.write(f"{data['n_days']} days, {data['start']} to {data['end']}. "
                 f"Source: {data['provider']}.")
        st.caption("Prices are adjusted closes (splits and dividends included).")
        st.dataframe(frame.tail(20))
        st.download_button("Download this analysis (JSON)",
                           json.dumps(analysis, indent=1),
                           file_name=f"analysis_{analysis['ticker']}.json",
                           key="download")
        saved = pipeline.saved_headlines(source)
        if saved is None:
            st.info("No saved pipeline output yet. Run `python code/pipeline.py` "
                    "to write it to data/output/.")
        else:
            st.subheader("Saved pipeline output (data/output/)")
            st.dataframe(saved.round(3), hide_index=True)
        st.caption("Headline rules, in settings.py: " + ", ".join(HEADLINES))
