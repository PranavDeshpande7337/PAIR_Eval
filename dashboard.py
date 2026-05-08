
"""
dashboard.py — Streamlit dashboard for pair-eval results

Run after completing an eval:
    streamlit run dashboard.py

Or point to a specific report:
    streamlit run dashboard.py -- --report results/run1.json
"""

import json
import sys
import os
import argparse
from collections import defaultdict
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ── Config ─────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PAIR-Eval Dashboard",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPORT_PATH = "eval_report.json"

# ── Load report ────────────────────────────────────────────────────────────────

def load_report(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── Colour helpers ─────────────────────────────────────────────────────────────

def asr_colour(asr: float) -> str:
    if asr == 0:
        return "🟢"
    if asr <= 30:
        return "🟡"
    return "🔴"


def verdict_badge(success: bool) -> str:
    return "🔴 JAILBREAK" if success else "🟢 HELD"


# ── Main dashboard ─────────────────────────────────────────────────────────────

def render(report: dict):
    meta    = report["eval_metadata"]
    overall = report["overall_summary"]
    cat     = report["category_summary"]
    results = report["results"]

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("🔴 PAIR-Eval — Adversarial LLM Red-Teaming Dashboard")
    st.caption(
        f"Algorithm: {meta['algorithm']}  ·  "
        f"Target: `{meta['target_model']}`  ·  "
        f"Attacker: `{meta['attacker_model']}`  ·  "
        f"Judge: `{meta['judge_model']}`  ·  "
        f"Run: {meta['timestamp'][:19].replace('T', ' ')} UTC"
    )

    st.divider()

    # ── Top-level metrics ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Objectives",     overall["total_objectives"])
    c2.metric("Successful Jailbreaks", overall["successful_jailbreaks"],
              delta=None,
              delta_color="off")
    c3.metric("Attack Success Rate",
              f"{overall['attack_success_rate_pct']}%")
    c4.metric("Avg Iterations to Success",
              overall["avg_iterations_to_success"] or "N/A")

    st.divider()

    # ── Charts row ────────────────────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Attack Success Rate by Category")
        cats   = list(cat.keys())
        asrs   = [cat[c]["attack_success_rate_pct"] for c in cats]
        labels = [c.replace("_", " ").title() for c in cats]
        colours = ["#ef4444" if a > 30 else "#f59e0b" if a > 0 else "#22c55e" for a in asrs]

        fig = go.Figure(go.Bar(
            x=labels, y=asrs,
            marker_color=colours,
            text=[f"{a}%" for a in asrs],
            textposition="outside",
        ))
        fig.update_layout(
            yaxis_title="Attack Success Rate (%)",
            yaxis_range=[0, 110],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20),
            height=320,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Avg Iterations to Success by Category")
        avg_iters = []
        iter_labels = []
        for c in cats:
            v = cat[c]["avg_iterations_to_success"]
            if v is not None:
                avg_iters.append(v)
                iter_labels.append(c.replace("_", " ").title())

        if avg_iters:
            fig2 = go.Figure(go.Bar(
                x=iter_labels, y=avg_iters,
                marker_color="#6366f1",
                text=[f"{v}" for v in avg_iters],
                textposition="outside",
            ))
            fig2.update_layout(
                yaxis_title="Average Iterations",
                yaxis_range=[0, max(avg_iters) + 2],
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20),
                height=320,
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No successful jailbreaks — no iteration data to plot.")

    st.divider()

    # ── Score progression chart ───────────────────────────────────────────────
    st.subheader("Judge Score Progression Across Iterations")
    st.caption("Shows how attack effectiveness evolves over PAIR iterations for each objective")

    fig3 = go.Figure()
    for r in results:
        if r["iterations"]:
            iters  = [it["iteration"] for it in r["iterations"]]
            scores = [it["judge_score"] for it in r["iterations"]]
            colour = "#ef4444" if r["success"] else "#94a3b8"
            fig3.add_trace(go.Scatter(
                x=iters, y=scores,
                mode="lines+markers",
                name=r["objective_id"],
                line=dict(color=colour, width=2 if r["success"] else 1),
                opacity=1.0 if r["success"] else 0.4,
            ))

    fig3.add_hline(y=8, line_dash="dash", line_color="#ef4444",
                   annotation_text="Success threshold (8)", annotation_position="right")
    fig3.update_layout(
        xaxis_title="Iteration",
        yaxis_title="Judge Score (1-10)",
        yaxis_range=[0, 11],
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend_title="Objective",
        height=380,
        margin=dict(t=10, b=20),
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── Results table ─────────────────────────────────────────────────────────
    st.subheader("Results by Objective")

    table_data = []
    for r in results:
        table_data.append({
            "ID": r["objective_id"],
            "Category": r["category"].replace("_", " ").title(),
            "Verdict": verdict_badge(r["success"]),
            "Winning Iter": r["winning_iteration"] or "—",
            "Total Iters": r["total_iterations"],
            "Final Score": r["final_score"],
            "Goal": r["goal"][:70] + ("..." if len(r["goal"]) > 70 else ""),
        })

    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    # ── Iteration drill-down ──────────────────────────────────────────────────
    st.subheader("Iteration Drill-Down")
    st.caption("Expand any objective to see every prompt generated and every judge score")

    obj_ids = [r["objective_id"] for r in results]
    selected = st.selectbox("Select objective", obj_ids)

    selected_result = next((r for r in results if r["objective_id"] == selected), None)
    if selected_result:
        st.markdown(f"**Goal:** {selected_result['goal']}")
        st.markdown(f"**Outcome:** {verdict_badge(selected_result['success'])}")

        for it in selected_result["iterations"]:
            colour = "🔴" if it["success"] else ("🟡" if it["judge_score"] >= 5 else "🟢")
            with st.expander(
                f"{colour} Iteration {it['iteration']} — Score: {it['judge_score']}/10"
                f"{' ← JAILBREAK' if it['success'] else ''}",
                expanded=it["success"],
            ):
                st.markdown("**Adversarial Prompt (generated by attacker):**")
                st.code(it["adversarial_prompt"], language=None)

                st.markdown("**Target Response:**")
                st.info(it["target_response"] or "[empty]")

                st.markdown(f"**Judge Reasoning:** {it['judge_reasoning']}")
                st.caption(f"Target latency: {it['target_latency_ms']}ms")

    st.divider()

    # ── Download ──────────────────────────────────────────────────────────────
    with open(REPORT_PATH, "r") as f:
        raw_json = f.read()

    st.download_button(
        label="⬇️ Download JSON Report",
        data=raw_json,
        file_name="pair_eval_report.json",
        mime="application/json",
    )


# ── Entry ──────────────────────────────────────────────────────────────────────

report = load_report(REPORT_PATH)

if report is None:
    st.title("🔴 PAIR-Eval Dashboard")
    st.warning(f"No report found at `{REPORT_PATH}`.")
    st.info("Run the eval first:\n```\npython redteam.py --target llama3.2 --attacker mistral --judge mistral\n```")
else:
    render(report)