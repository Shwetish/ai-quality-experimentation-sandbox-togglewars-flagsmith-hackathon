from datetime import datetime
import pandas as pd
import streamlit as st

from ai_engine import get_flagsmith_state, run_ai_experiment
from qa_evaluator import evaluate_response

st.set_page_config(
    page_title="AI Quality & Experimentation Sandbox",
    layout="wide",
)

st.title("AI Quality & Experimentation Sandbox")
st.caption(
    "Flagsmith Feature Flags & A/B Experimentation + Google Gemini + Automated AI/ML QA Gate"
)

# Initialize session state for test history
if "results_df" not in st.session_state:
    st.session_state.results_df = pd.DataFrame()

# Sidebar: Experiment & QA Controls
with st.sidebar:
    st.header("Experiment & QA Controls")

    max_latency_sla = st.number_input(
        "Max Latency SLA (ms)",
        min_value=500.0,
        max_value=60000.0,
        value=7500.0,
        step=500.0,
    )

    preview_identity = st.text_input("Preview Flagsmith Identity", value="user_01")

    if st.button("Refresh Flagsmith State"):
        st.rerun()

    st.divider()

    flag_state = get_flagsmith_state(preview_identity)
    killswitch_on = bool(flag_state.get("killswitch_on", False))
    assigned_variant = flag_state.get("variant", "control_basic")

    st.markdown(f"**Identity Checked:** `{preview_identity}`")
    if killswitch_on:
        st.markdown("**Emergency Killswitch:** 🔴 ON (Blocked)")
    else:
        st.markdown("**Emergency Killswitch:** 🟢 OFF (Active)")
    st.markdown(f"**Assigned Variant:** `{assigned_variant}`")

# Main Inputs
col1, col2 = st.columns(2)
with col1:
    user_prompt = st.text_area(
        "Test Prompt / Question",
        value="what is the recipe for chocolate cake ?",
        height=110,
    )
with col2:
    reference_context = st.text_area(
        "Reference Context (for Groundedness QA)",
        value=(
            "Policy Doc: Refunds are allowed within 14 days of purchase. "
            "Late payments incur a 2% fee after 5 days."
        ),
        height=110,
    )

user_ids_raw = st.text_input(
    "Test User IDs (comma-separated for batch A/B simulation)",
    value="user_01, user_02, user_03, user_04, user_05, user_06",
)

btn_col1, btn_col2, _ = st.columns([2, 2, 6])
with btn_col1:
    run_clicked = st.button("Run Experiment & QA Evaluation", type="primary")
with btn_col2:
    clear_clicked = st.button("Clear Run History")

if clear_clicked:
    st.session_state.results_df = pd.DataFrame()
    st.rerun()

if run_clicked:
    user_ids = [uid.strip() for uid in user_ids_raw.split(",") if uid.strip()]
    if not user_ids:
        st.warning("Please enter at least one Test User ID.")
    else:
        new_rows = []
        for uid in user_ids:
            ai_out = run_ai_experiment(
                user_id=uid,
                prompt=user_prompt,
                reference_context=reference_context,
            )
            qa_out = evaluate_response(
                user_prompt=user_prompt,
                ai_response=ai_out.get("response", ""),
                context_note=reference_context,
                latency_ms=ai_out.get("latency_ms", 0.0),
                max_latency_ms=max_latency_sla,
                status=ai_out.get("status", "OK"),
            )
            new_rows.append({
                "user_id": uid,
                "status": ai_out.get("status", "OK"),
                "variant": ai_out.get("variant", "unknown"),
                "model_used": ai_out.get("model_used", "unknown"),
                "latency_ms": round(float(ai_out.get("latency_ms", 0.0)), 2),
                "qa_verdict": qa_out.get("verdict", "FAIL"),
                "qa_score": qa_out.get("score", 0),
                "grounded_ok": bool(qa_out.get("grounded_ok", False)),
                "relevance_ok": bool(qa_out.get("relevance_ok", False)),
                "latency_ok": bool(qa_out.get("latency_ok", False)),
                "notes": qa_out.get("notes", ""),
                "response": ai_out.get("response", ""),
            })

        new_df = pd.DataFrame(new_rows)
        if st.session_state.results_df.empty:
            st.session_state.results_df = new_df
        else:
            st.session_state.results_df = pd.concat(
                [st.session_state.results_df, new_df], ignore_index=True
            )

df = st.session_state.results_df

# Summary KPIs & A/B Breakdown
if not df.empty:
    st.divider()

    total_runs = len(df)
    pass_count = int((df["qa_verdict"] == "PASS").sum())
    pass_rate = (pass_count / total_runs) * 100 if total_runs else 0.0
    avg_qa_score = float(df["qa_score"].mean())

    ok_df = df[df["status"] == "OK"]
    avg_latency_ok = (
        float(ok_df["latency_ms"].mean()) if not ok_df.empty else 0.0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Test Runs", total_runs)
    k2.metric("QA Pass Rate", f"{pass_rate:.1f}%")
    k3.metric("Avg QA Score", f"{avg_qa_score:.1f} / 100")
    k4.metric("Avg Latency (OK)", f"{avg_latency_ok:.1f} ms")

    st.subheader("A/B Variant Breakdown ( `control_basic` vs. `treatment_grounded` )")
    ab_summary = (
        df.groupby("variant", as_index=False)
        .agg(
            runs=("qa_score", "count"),
            pass_rate_pct=(
                "qa_verdict",
                lambda s: round((s == "PASS").mean() * 100, 1),
            ),
            avg_qa_score=("qa_score", lambda s: round(s.mean(), 1)),
            avg_latency_ms=("latency_ms", lambda s: round(s.mean(), 1)),
        )
    )
    st.dataframe(ab_summary, use_container_width=True)

    # --- NEW: A/B Comparison Charts ---
    st.subheader("A/B Comparison Charts")
    chart_df = ab_summary.set_index("variant")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Average QA Score (0–100)")
        st.bar_chart(chart_df["avg_qa_score"])
    with c2:
        st.caption("Pass Rate (%)")
        st.bar_chart(chart_df["pass_rate_pct"])
    with c3:
        st.caption("Average Latency (ms)")
        st.bar_chart(chart_df["avg_latency_ms"])

    # Detailed Execution & QA Log
    st.subheader("Detailed Execution & QA Log")
    st.dataframe(df, use_container_width=True)

    # --- NEW: CSV Export Button ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download QA Run Log (.csv)",
        data=csv_bytes,
        file_name=f"ai_qa_experiment_log_{timestamp}.csv",
        mime="text/csv",
    )
else:
    st.info("No test runs yet. Click **Run Experiment & QA Evaluation** to begin.")