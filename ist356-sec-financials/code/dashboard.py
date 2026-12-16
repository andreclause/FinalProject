"""Dashboard: compare companies' financial health using the pipeline's output.

    python code/pipeline.py          # build cache/company_financials.csv first
    streamlit run code/dashboard.py

Reads only the CSV the pipeline saved; it never calls the SEC itself.

Loads saved CSV data by default and can download a user-entered ticker through SEC EDGAR.
"""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import config
import pipeline
import sec_client
import transform

# The smoke test points this at a test file; normally it's cache/company_financials.csv
DATA_FILE = Path(os.getenv("FINANCIALS_CSV", config.OUTPUT_CSV))

# One color per company, assigned in a fixed order so a company keeps its color
# when you add or remove others in the filter.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MAX_COMPANIES = len(PALETTE)

BAR_METRICS = ["net_margin", "operating_margin", "revenue_growth"]


@st.cache_data
def load_financials(path: str) -> pd.DataFrame:
    """Read the pipeline output once; Streamlit reuses it on every rerun."""
    # cik is an ID, not a number: read it as text so the leading zeros survive
    return pd.read_csv(path, parse_dates=["period_end"], dtype={"cik": str})


def fmt_money(x) -> str:
    """$383.3B, or $862M for smaller amounts; losses get a leading minus sign."""
    if pd.isna(x):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}${x / 1e9:,.1f}B" if x >= 1e9 else f"{sign}${x / 1e6:,.0f}M"


def fmt_pct(x) -> str:
    return "—" if pd.isna(x) else f"{x:.1%}"


def fmt_ratio(x) -> str:
    return "—" if pd.isna(x) else f"{x:.2f}"


def takeaways(latest: pd.DataFrame) -> list[str]:
    """A few plain-English findings from each company's latest year."""
    if len(latest) == 1:
        r = latest.iloc[0]
        return [
            f"**{r['company']}** (FY{r['fiscal_year']}): revenue {fmt_money(r['revenue'])}, "
            f"net margin {fmt_pct(r['net_margin'])}, revenue growth {fmt_pct(r['revenue_growth'])} "
            f"({r['health_summary']})."
        ]

    lines = []
    by_margin = latest.dropna(subset=["net_margin"]).sort_values("net_margin", ascending=False)
    if len(by_margin) >= 2:
        top, bottom = by_margin.iloc[0], by_margin.iloc[-1]
        lines.append(
            f"**{top['company']}** keeps the most of each sales dollar as profit "
            f"(net margin {fmt_pct(top['net_margin'])}); **{bottom['company']}** keeps the least "
            f"({fmt_pct(bottom['net_margin'])})."
        )
    by_growth = latest.dropna(subset=["revenue_growth"]).sort_values("revenue_growth", ascending=False)
    if len(by_growth) >= 2:
        fastest, slowest = by_growth.iloc[0], by_growth.iloc[-1]
        lines.append(
            f"Fastest revenue growth: **{fastest['company']}** ({fmt_pct(fastest['revenue_growth'])} "
            f"vs. the year before); slowest: **{slowest['company']}** ({fmt_pct(slowest['revenue_growth'])})."
        )
    biggest = latest.loc[latest["revenue"].idxmax()]
    lines.append(f"Largest by revenue: **{biggest['company']}** ({fmt_money(biggest['revenue'])}).")
    losing = latest.loc[latest["net_income"] < 0, "company"].tolist()
    if losing:
        lines.append("Lost money in their latest year: " + ", ".join(f"**{c}**" for c in losing) + ".")
    return lines


# --- Page -----------------------------------------------------------------------

st.set_page_config(page_title="Company Financial Health", layout="wide")
st.title("How healthy are these companies?")
st.caption(
    "Yearly figures from 10-K annual reports filed with the SEC (EDGAR XBRL API), "
    "built by `code/pipeline.py`. For learning, not investment advice."
)

if not DATA_FILE.exists():
    st.error(f"No data at `{DATA_FILE}`. Run `python code/pipeline.py` first, then refresh this page.")
    st.stop()

df = load_financials(str(DATA_FILE))
names = df.drop_duplicates("ticker").set_index("ticker")["company"].to_dict()
all_tickers = sorted(df["ticker"].unique())

# --- Filters --------------------------------------------------------------------

with st.sidebar:
    st.header("Filters")

    with st.form("load_custom_ticker", clear_on_submit=True):
        ticker_input = st.text_input(
            "Add a stock ticker",
            key="custom_ticker",
            type="search",
            placeholder="For example: MSFT or BRK.B",
        )
        load_ticker = st.form_submit_button(
            "Load ticker", icon=":material/add:", key="load_custom_ticker"
        )

    if load_ticker:
        ticker = transform.normalize_ticker(ticker_input)
        if not ticker:
            st.warning("Enter a stock ticker, such as MSFT.")
        elif ticker in all_tickers:
            st.info(f"{ticker} is already loaded.")
        else:
            try:
                with st.spinner(f"Loading {ticker} from SEC EDGAR…"):
                    new_financials = pipeline.run_pipeline(
                        [ticker],
                        cache_dir=config.CACHE_DIR,
                        output_csv=DATA_FILE,
                    )

                combined = pd.concat([df, new_financials], ignore_index=True)
                combined = combined.drop_duplicates(
                    subset=["ticker", "fiscal_year", "period_end"], keep="last"
                ).sort_values(["ticker", "fiscal_year"])
                combined.to_csv(DATA_FILE, index=False)
                load_financials.clear()
                st.success(f"Loaded {ticker}.")
                st.rerun()
            except (pipeline.PipelineError, sec_client.SecApiError) as exc:
                st.error(str(exc))

    selected = st.multiselect(
        "Companies",
        options=all_tickers,
        default=all_tickers[:MAX_COMPANIES],
        format_func=lambda t: f"{t} – {names.get(t, t)}",
        max_selections=MAX_COMPANIES,
    )
    first_year, last_year = int(df["fiscal_year"].min()), int(df["fiscal_year"].max())
    if first_year < last_year:
        year_range = st.slider(
            "Fiscal years", first_year, last_year, value=(max(first_year, last_year - 9), last_year)
        )
    else:
        year_range = (first_year, last_year)
    metric = st.selectbox(
        "Metric for the trend chart",
        options=config.DOLLAR_METRICS + config.PERCENT_METRICS + config.RATIO_METRICS,
        format_func=lambda m: config.METRIC_LABELS[m],
    )

if not selected:
    st.info("Pick at least one company in the sidebar.")
    st.stop()

if len(all_tickers) <= MAX_COMPANIES:
    colors = {t: PALETTE[i] for i, t in enumerate(all_tickers)}
else:  # more companies than colors: color by selection order instead
    colors = {t: PALETTE[i] for i, t in enumerate(selected)}

view = df[df["ticker"].isin(selected) & df["fiscal_year"].between(*year_range)]
if view.empty:
    st.warning("No data for those companies in that year range.")
    st.stop()

latest = transform.latest_snapshot(view)

# --- Takeaways --------------------------------------------------------------------

st.subheader("What the latest annual reports say")
st.markdown("\n".join(f"- {line}" for line in takeaways(latest)))

# --- Trend chart --------------------------------------------------------------------

label = config.METRIC_LABELS[metric]
plot_df = view[["ticker", "company", "fiscal_year", metric]].dropna(subset=[metric]).copy()
if metric in config.DOLLAR_METRICS:
    plot_df["y"] = plot_df[metric] / 1e9
    y_title, hover_fmt, tick_fmt = f"{label} ($ billions)", ",.1f", None  # let Plotly pick
elif metric in config.PERCENT_METRICS:
    plot_df["y"] = plot_df[metric]
    y_title, hover_fmt, tick_fmt = label, ".1%", ".0%"
else:
    plot_df["y"] = plot_df[metric]
    y_title, hover_fmt, tick_fmt = label, ".2f", ".1f"

st.subheader(f"{label} over time")
fig = px.line(
    plot_df,
    x="fiscal_year",
    y="y",
    color="ticker",
    markers=True,
    color_discrete_map=colors,
    labels={"fiscal_year": "Fiscal year", "y": y_title, "ticker": "Company"},
)
fig.update_traces(
    line={"width": 2},
    marker={"size": 8},
    hovertemplate="%{fullData.name}: %{y:" + hover_fmt + "}<extra></extra>",
)
fig.update_layout(hovermode="x unified", xaxis_dtick=1)
if tick_fmt:
    fig.update_yaxes(tickformat=tick_fmt)
if (plot_df["y"] < 0).any():
    fig.add_hline(y=0, line_width=1, line_color="gray")
st.plotly_chart(fig, alt=f"Trend of {label.lower()} for the selected companies over time")
if metric == "total_liabilities" and view["liabilities_estimated"].any():
    st.caption("Some companies don't report total liabilities; those years use assets minus equity.")

# --- Latest-year comparison ------------------------------------------------------------

st.subheader("Profitability and growth, latest fiscal year")
bars = transform.to_long(latest, BAR_METRICS).dropna(subset=["value"])
bars["metric"] = bars["metric"].map(config.METRIC_LABELS)
if bars.empty:
    st.info("Not enough data for this comparison.")
else:
    bar_fig = px.bar(
        bars,
        x="metric",
        y="value",
        color="ticker",
        barmode="group",
        color_discrete_map=colors,
        category_orders={"ticker": selected, "metric": [config.METRIC_LABELS[m] for m in BAR_METRICS]},
        labels={"metric": "", "value": "", "ticker": "Company"},
    )
    bar_fig.update_traces(hovertemplate="%{fullData.name}: %{y:.1%}<extra></extra>")
    bar_fig.update_layout(yaxis_tickformat=".0%", bargap=0.25, bargroupgap=0.1)
    bar_fig.add_hline(y=0, line_width=1, line_color="gray")
    st.plotly_chart(bar_fig)
    st.caption("Each company's most recent fiscal year in the selected range. Fiscal years end in different months.")

# --- Table -------------------------------------------------------------------------------

st.subheader("Snapshot table")
table = pd.DataFrame({
    "Company": latest["company"],
    "Fiscal year": latest["fiscal_year"],
    "Revenue": latest["revenue"].map(fmt_money),
    "Net income": latest["net_income"].map(fmt_money),
    "Net margin": latest["net_margin"].map(fmt_pct),
    "Revenue growth": latest["revenue_growth"].map(fmt_pct),
    "Return on equity": latest["return_on_equity"].map(fmt_pct),
    "Liabilities / equity": latest["liabilities_to_equity"].map(fmt_ratio),
    "Summary": latest["health_summary"],
})
st.dataframe(table, hide_index=True, alt="Latest annual financial metrics for selected companies")
st.caption(
    "Summary labels are rules of thumb: high margin = net margin of 15% or more; "
    "heavily leveraged = liabilities more than 3x equity."
)

with st.expander("All rows in the current filter"):
    st.dataframe(view, hide_index=True)
    st.download_button(
        "Download as CSV",
        data=view.to_csv(index=False),
        file_name="company_financials_filtered.csv",
        mime="text/csv",
    )
