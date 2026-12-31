"""Streamlit dashboard."""
import pandas as pdb
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pods.config import Config
from pods.engine import drawdown
from pods.report import run_platform

st.set_page_config(page_title="Pod risk desk", layout="wide")
st.title("Pod risk desk")


@st.cache_data(ttl=3600, show_spinner="Running the platform")
def run(demo, params):
    return run_platform(Config(**params), demo)


with st.sidebar:
    demo = st.toggle("Synthetic demo data", False)
    params = dict(
        target_vol=st.slider("Target volatility", .02, .20, .08, .01),
        kelly=st.slider("Kelly fraction", .05, 1.0, .25, .05),
        max_leverage=st.slider("Maximum gross leverage", .5, 4.0, 2.0, .25),
        capital=st.number_input("Capital ($ millions)", 10, 20000, 500) * 1e6)
try:
    res = run(demo, params)
except Exception as exc:  # show a readable message instead of a traceback
    st.error(f"Could not run: {exc}")
    st.stop()

on, off, pods = res["on"], res["off"], res["pods"]
if demo:
    st.warning("Synthetic data. These numbers say nothing about real markets.")
st.caption(f"Data through {on['returns'].index[-1]:%d %b %Y}")
tabs = st.tabs(["Limits", "Capital and risk", "Performance", "Reports"])

with tabs[0]:
    colors = {"OK": "#2E7D5B", "WARNING": "#C98A12", "BREACH": "#B3362D"}
    lim = res["limits"]
    fig = px.bar(lim, x="usage", y="limit", color="status", orientation="h",
                 color_discrete_map=colors, title="Share of each limit in use")
    fig.add_vline(x=1, line_dash="dash")
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(lim, hide_index=True, use_container_width=True)

with tabs[1]:
    names = list(pods.index)
    tickers = list(on["book"].index)
    labels = ["Firm capital", *names, *tickers]
    src, dst, val = [], [], []
    for i, p in enumerate(names, 1):
        wt = pods.capital_weight[p]
        src.append(0); dst.append(i); val.append(wt * on["book"][p].abs().sum())
        for j, t in enumerate(tickers):
            src.append(i); dst.append(1 + len(names) + j)
            val.append(wt * abs(on["book"].loc[t, p]))
    st.subheader("Gross exposure flow from firm to pods to assets")
    st.plotly_chart(go.Figure(go.Sankey(
        node=dict(label=labels, color="#0F6E8C", pad=12),
        link=dict(source=src, target=dst, value=val))), use_container_width=True)
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(res["corr"], zmin=-1, zmax=1, text_auto=".2f",
                             color_continuous_scale="RdBu_r",
                             title="Pod correlation (shrunk)"), use_container_width=True)
    b.plotly_chart(px.bar(pods, y=["capital_weight", "risk_contribution"],
                          barmode="group", title="Capital versus risk"),
                   use_container_width=True)
    st.plotly_chart(px.bar(res["exposure"], title="Net firm exposure"),
                    use_container_width=True)
    st.dataframe(pods, use_container_width=True)

with tabs[2]:
    nav = pd.DataFrame({"With stops": (1 + on["returns"]).cumprod(),
                        "No stops": (1 + off["returns"]).cumprod()})
    st.plotly_chart(px.line(nav, title="Growth of $1"), use_container_width=True)
    dd = pd.DataFrame({"With stops": drawdown(on["returns"]),
                       "No stops": drawdown(off["returns"])})
    st.plotly_chart(px.area(dd, title="Firm drawdown").update_traces(stackgroup=None),
                    use_container_width=True)
    st.plotly_chart(px.area(on["weights"], title="Pod capital over time"),
                    use_container_width=True)
    st.dataframe(res["metrics"].style.format("{:.3f}"), use_container_width=True)
    lo, hi = res["ci"]
    st.write(f"Sharpe difference from stops, 90% interval: {lo:+.2f} to {hi:+.2f}")

with tabs[3]:
    for key, label in (("risk_report", "risk report"), ("letter", "investor letter")):
        st.markdown(res[key])
        st.download_button(f"Download {label}", res[key], f"{key}.md")