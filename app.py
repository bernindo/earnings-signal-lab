from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import REPORT_PATH, RESULTS_PATH, SIGNALS_PATH

st.set_page_config(page_title="Earnings Signal Lab", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
      :root {
        --ink: #17201c;
        --muted: #66706a;
        --surface: #ffffff;
        --canvas: #f5f6f3;
        --line: #dfe4df;
        --accent: #145c45;
        --accent-soft: #e7f0eb;
        --warn: #8a6116;
        --warn-soft: #f7f0df;
      }

      .stApp { background: var(--canvas); color: var(--ink); }
      .stAppHeader, footer { display: none; }
      .block-container { max-width: 1180px; padding: 3.5rem 2rem 4.5rem; }
      html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }
      h1, h2, h3 { color: var(--ink); letter-spacing: -0.035em; }
      h1 { max-width: 850px; font-size: clamp(2.45rem, 5vw, 4.6rem) !important; line-height: 1.01 !important; }
      h2 { font-size: 1.75rem !important; margin-top: 0 !important; }
      h3 { font-size: 1.15rem !important; }
      p { line-height: 1.6; }

      .eyebrow {
        color: var(--accent); font-size: .76rem; font-weight: 750;
        letter-spacing: .11em; text-transform: uppercase; margin-bottom: .8rem;
      }
      .hero-copy {
        max-width: 760px; color: var(--muted); font-size: 1.08rem;
        line-height: 1.65; margin: .75rem 0 2rem;
      }
      .result-card {
        background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
        padding: 1.45rem 1.55rem; margin: .4rem 0 1.15rem;
        box-shadow: 0 8px 28px rgba(23, 32, 28, .045);
      }
      .result-label {
        color: var(--accent); font-size: .72rem; font-weight: 750;
        letter-spacing: .1em; text-transform: uppercase; margin-bottom: .45rem;
      }
      .result-title { color: var(--ink); font-size: 1.35rem; font-weight: 700; margin-bottom: .35rem; }
      .result-copy { color: var(--muted); font-size: .95rem; line-height: 1.55; max-width: 900px; }

      div[data-testid="stMetric"] {
        min-height: 126px; background: var(--surface); border: 1px solid var(--line);
        border-radius: 16px; padding: 1.15rem 1.2rem;
        box-shadow: none;
      }
      div[data-testid="stMetricLabel"] { color: var(--muted); font-size: .78rem; }
      div[data-testid="stMetricValue"] { color: var(--ink); font-size: 1.8rem; letter-spacing: -.035em; }
      div[data-testid="stMetric"] [data-testid="stCaptionContainer"] { color: var(--muted); }

      .section-kicker { color: var(--muted); font-size: .95rem; margin: -.45rem 0 1.25rem; }
      .chart-note { color: var(--muted); font-size: .82rem; margin-top: -.35rem; }
      .reading-card {
        height: 100%; background: var(--surface); border: 1px solid var(--line);
        border-radius: 14px; padding: 1rem 1.05rem;
      }
      .reading-number {
        display: inline-flex; width: 1.6rem; height: 1.6rem; align-items: center;
        justify-content: center; border-radius: 50%; background: var(--accent-soft);
        color: var(--accent); font-size: .78rem; font-weight: 750; margin-bottom: .65rem;
      }
      .reading-title { color: var(--ink); font-size: .92rem; font-weight: 700; margin-bottom: .3rem; }
      .reading-copy { color: var(--muted); font-size: .83rem; line-height: 1.5; }

      div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
      div[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; }
      div[data-testid="stSelectbox"] > label { color: var(--ink); font-weight: 650; }
      .stSelectbox [data-baseweb="select"] > div {
        background: var(--surface); border-color: var(--line); border-radius: 10px;
      }
      .research-note {
        background: var(--warn-soft); border-left: 3px solid var(--warn);
        border-radius: 0 10px 10px 0; color: #5f491d; padding: .9rem 1rem;
        font-size: .88rem; line-height: 1.55; margin: .8rem 0 1.2rem;
      }
      .divider { height: 1px; background: var(--line); margin: 3rem 0; }

      @media (max-width: 700px) {
        .block-container { padding: 2rem 1rem 3rem; }
        h1 { font-size: 2.55rem !important; }
        .hero-copy { font-size: 1rem; }
        .result-card { padding: 1.15rem; }
        div[data-testid="stMetric"] { min-height: 104px; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

if not SIGNALS_PATH.exists() or not RESULTS_PATH.exists():
    st.error("Analysis data are unavailable. Run `.venv/bin/python scripts/run_pipeline.py` and reload.")
    st.stop()

panel = pd.read_csv(SIGNALS_PATH)
results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
primary = results["univariate_hedge_model"]
p_value = primary["p_values_hc3"]["hedge_rate_per_1k"]
r_squared = primary["r_squared"]
slope = primary["coefficients"]["hedge_rate_per_1k"]
intercept = primary["coefficients"]["const"]
confidence_interval = primary["confidence_intervals_95_hc3"]["hedge_rate_per_1k"]

st.markdown('<div class="eyebrow">Exploratory financial-language research</div>', unsafe_allow_html=True)
st.title("Is cautious earnings-call language associated with short-term drawdowns?")
st.markdown(
    """
    <div class="hero-copy">
      This dashboard tests whether more hedging language in an earnings call is associated with a worse
      share-price drawdown over the following five trading sessions.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="result-card">
      <div class="result-label">Result from this sample</div>
      <div class="result-title">No clear relationship emerged.</div>
      <div class="result-copy">
        The estimated effect is {slope:.2%} for each additional hedge term per 1,000 words,
        but the result is not statistically significant (p = {p_value:.3f}). The 95% confidence interval
        runs from {confidence_interval[0]:.2%} to {confidence_interval[1]:.2%}, so the data are compatible
        with both a negative and a positive relationship.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Earnings calls", f"{len(panel)}", help="One observation per earnings call")
c2.metric("Companies", f"{panel['ticker'].nunique()}", help="US-listed companies represented in the sample")
c3.metric("Variation explained", f"{r_squared:.1%}", help="R² of the prespecified single-variable model")
c4.metric("HC3 p-value", f"{p_value:.3f}", help="A high p-value means the sample does not provide clear evidence of an association")

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.header("The relationship in the data")
st.markdown(
    '<div class="section-kicker">Each dot is one earnings call. Use the filter to focus on a single company.</div>',
    unsafe_allow_html=True,
)

ticker_options = ["All companies"] + sorted(panel["ticker"].unique().tolist())
selected_ticker = st.selectbox("Company", ticker_options)
view_panel = panel if selected_ticker == "All companies" else panel.loc[panel["ticker"] == selected_ticker]

fig = px.scatter(
    view_panel,
    x="hedge_rate_per_1k",
    y="drawdown_5d",
    hover_name="ticker",
    hover_data={
        "date": True,
        "hedge_rate_per_1k": ":.2f",
        "drawdown_5d": ":.1%",
        "sentiment_score_0_10": ":.1f",
    },
    labels={
        "date": "Call date",
        "hedge_rate_per_1k": "Hedge terms per 1,000 words",
        "drawdown_5d": "Worst return over five sessions",
        "sentiment_score_0_10": "Sentiment score",
    },
)

x_min = float(view_panel["hedge_rate_per_1k"].min())
x_max = float(view_panel["hedge_rate_per_1k"].max())
x_line = np.linspace(x_min, x_max if x_max > x_min else x_min + 0.01, 100)
fig.add_trace(
    go.Scatter(
        x=x_line,
        y=intercept + slope * x_line,
        mode="lines",
        name="Overall model estimate",
        line={"color": "#145c45", "width": 2.5},
        hovertemplate="Overall model estimate<extra></extra>",
    )
)
fig.add_hline(y=0, line_width=1, line_color="#aeb7b1")
fig.update_traces(
    selector={"mode": "markers"},
    marker={"color": "#6f7c75", "size": 10, "opacity": 0.78, "line": {"color": "#ffffff", "width": 1}},
)
fig.update_layout(
    height=500,
    margin={"l": 10, "r": 10, "t": 24, "b": 10},
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font={"family": "-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "color": "#34413a", "size": 13},
    hoverlabel={"bgcolor": "#17201c", "font_color": "#ffffff"},
    legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "right", "x": 1},
    xaxis={"showgrid": False, "zeroline": False, "title_standoff": 16},
    yaxis={"tickformat": ".0%", "gridcolor": "#e8ece8", "zeroline": False, "title_standoff": 16},
)
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})
st.markdown(
    f'<div class="chart-note">The green line is the estimate from the model fitted across all {len(panel):,} calls. A flatter line means a weaker relationship.</div>',
    unsafe_allow_html=True,
)

st.markdown("### How to read this chart")
r1, r2, r3 = st.columns(3)
with r1:
    st.markdown(
        '<div class="reading-card"><div class="reading-number">1</div><div class="reading-title">Move right</div>'
        '<div class="reading-copy">The call contains more cautious or qualifying terms per 1,000 words.</div></div>',
        unsafe_allow_html=True,
    )
with r2:
    st.markdown(
        '<div class="reading-card"><div class="reading-number">2</div><div class="reading-title">Move down</div>'
        '<div class="reading-copy">The share price experienced a deeper drawdown during the five-session window.</div></div>',
        unsafe_allow_html=True,
    )
with r3:
    st.markdown(
        '<div class="reading-card"><div class="reading-number">3</div><div class="reading-title">Read the line</div>'
        '<div class="reading-copy">Here it is almost flat, matching the model’s very low explanatory power.</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.header("Call-level results")
st.markdown(
    '<div class="section-kicker">The same observations behind the chart, shown with reader-friendly labels.</div>',
    unsafe_allow_html=True,
)

table = view_panel[
    ["ticker", "date", "sentiment_score_0_10", "hedge_rate_per_1k", "return_5d", "drawdown_5d", "abnormal_return_5d"]
].copy()
table["return_5d"] *= 100
table["drawdown_5d"] *= 100
table["abnormal_return_5d"] *= 100

st.dataframe(
    table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "ticker": st.column_config.TextColumn("Company"),
        "date": st.column_config.DateColumn("Call date", format="YYYY-MM-DD"),
        "sentiment_score_0_10": st.column_config.NumberColumn("Tone score", format="%.1f"),
        "hedge_rate_per_1k": st.column_config.NumberColumn("Hedge terms / 1,000", format="%.2f"),
        "return_5d": st.column_config.NumberColumn("5-session return", format="%.1f%%"),
        "drawdown_5d": st.column_config.NumberColumn("Worst 5-session return", format="%.1f%%"),
        "abnormal_return_5d": st.column_config.NumberColumn("Return vs SPY", format="%.1f%%"),
    },
)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.header("Transcript signal explorer")
st.markdown(
    '<div class="section-kicker">Inspect published counts and matched terms without redistributing transcript text.</div>',
    unsafe_allow_html=True,
)
call_labels = (panel["ticker"] + " · " + panel["date"].astype(str)).tolist()
selected_call = st.selectbox("Call", call_labels)
call = panel.loc[(panel["ticker"] + " · " + panel["date"].astype(str)).eq(selected_call)].iloc[0]
e1, e2, e3, e4 = st.columns(4)
e1.metric("Tone score", f"{call['sentiment_score_0_10']:.1f}")
e2.metric("Hedge / 1,000", f"{call['hedge_rate_per_1k']:.2f}")
e3.metric("Uncertainty / 1,000", f"{call['uncertainty_rate_per_1k']:.2f}")
e4.metric("Return vs SPY", f"{call['abnormal_return_5d']:.1%}")
st.markdown(f"**Matched hedge terms:** {call.get('hedge_terms') or 'None in the published top-term list'}")
st.caption("Exact lexicon matches do not resolve context or negation. Full transcript text is not included in public outputs.")

st.markdown(
    """
    <div class="research-note">
      This is an exploratory study on a convenience sample. It does not establish causality and does not
      validate an investable trading signal.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Methodology, definitions and limitations"):
    st.markdown(REPORT_PATH.read_text(encoding="utf-8"))
