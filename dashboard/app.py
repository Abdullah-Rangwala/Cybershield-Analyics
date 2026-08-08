"""
CyberShield Analytics — Security Analyst Dashboard

Run:
    streamlit run dashboard/app.py
"""

import os
import sys
import time

import pandas as pd
import streamlit as st
import plotly.express as px

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ALERTS_LOG = os.path.join(DATA_DIR, "alerts_log.csv")

st.set_page_config(page_title="CyberShield Analytics", page_icon="🛡️", layout="wide")

PRIORITY_COLORS = {"high": "#e63946", "low": "#f4a261", "info": "#2a9d8f"}


@st.cache_data(ttl=2)
def load_alerts():
    if not os.path.exists(ALERTS_LOG):
        return pd.DataFrame()
    df = pd.read_csv(ALERTS_LOG)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def main():
    st.title("🛡️ CyberShield Analytics")
    st.caption("Distributed Cyber Threat Detection and Security Log Analytics — live agent dashboard")

    df = load_alerts()

    if df.empty:
        st.warning(
            "No alerts found yet. Run `python3 src/agent.py --n 1000` first to generate "
            "the alerts log, then refresh this page."
        )
        st.stop()

    if st.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

    # --- Top-level KPIs ---
    total = len(df)
    high = (df.priority == "high").sum()
    low = (df.priority == "low").sum()
    normal = (df.priority == "info").sum()
    fp_rate = ((df.true_label == "normal") & (df.predicted_category != "normal")).mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total log entries", f"{total:,}")
    c2.metric("🔴 High-priority alerts", f"{high:,}")
    c3.metric("🟡 Low-priority alerts", f"{low:,}")
    c4.metric("🟢 Normal traffic", f"{normal:,}")
    c5.metric("False positive rate", f"{fp_rate:.1%}")

    st.divider()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Attack category breakdown")
        cat_counts = df["predicted_category"].value_counts().reset_index()
        cat_counts.columns = ["category", "count"]
        fig = px.bar(
            cat_counts, x="category", y="count", color="category",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Alert priority split")
        pr_counts = df["priority"].value_counts().reset_index()
        pr_counts.columns = ["priority", "count"]
        fig2 = px.pie(
            pr_counts, names="priority", values="count",
            color="priority", color_discrete_map=PRIORITY_COLORS, hole=0.4,
        )
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Alerts over time")
    ts = df.set_index("timestamp").resample("1s").size().reset_index(name="events")
    if len(ts) > 1:
        fig3 = px.area(ts, x="timestamp", y="events")
        fig3.update_layout(height=300)
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Not enough time spread to plot a timeline (agent ran with --delay 0).")

    st.subheader("Top targeted services (high-priority alerts)")
    top_services = (
        df[df.priority == "high"]["src_service"].value_counts().head(10).reset_index()
    )
    top_services.columns = ["service", "high_priority_alerts"]
    fig4 = px.bar(top_services, x="service", y="high_priority_alerts", color_discrete_sequence=["#e63946"])
    fig4.update_layout(height=300)
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Recent alerts")
    recent = df.sort_values("timestamp", ascending=False).head(50)

    def highlight_priority(row):
        color = PRIORITY_COLORS.get(row["priority"], "#ffffff")
        return [f"background-color: {color}22"] * len(row)

    st.dataframe(
        recent[["timestamp", "src_service", "protocol", "predicted_category", "confidence", "priority"]]
        .style.apply(highlight_priority, axis=1),
        use_container_width=True,
        height=400,
    )


if __name__ == "__main__":
    main()
