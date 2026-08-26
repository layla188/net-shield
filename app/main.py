import os
import re
import sys

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline import NetShieldPipeline


MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NetShield | AI Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# LOAD PIPELINE
# ============================================================

@st.cache_resource
def load_pipeline():
    return NetShieldPipeline(
        tier1_path=os.path.join(
            MODELS_DIR,
            "tier1_xgboost.joblib"
        ),
        tier2_path=os.path.join(
            MODELS_DIR,
            "tier2_xgboost.joblib"
        ),
        feature_encoder_path=os.path.join(
            MODELS_DIR,
            "feature_encoder.joblib"
        ),
        label_encoder_path=os.path.join(
            MODELS_DIR,
            "label_encoder.joblib"
        ),
        feature_columns_path=os.path.join(
            MODELS_DIR,
            "feature_columns.joblib"
        ),
    )


try:
    pipeline = load_pipeline()
except FileNotFoundError as e:
    st.error(f"❌ {e}")
    st.stop()


# ============================================================
# HELPERS
# ============================================================

def read_metric(report_path, metric_name):
    """
    Read a numeric metric from a generated report.

    Example:
        Accuracy  : 0.9925 (99.25%)
    """

    if not os.path.exists(report_path):
        return None

    try:
        with open(
            report_path,
            "r",
            encoding="utf-8"
        ) as f:
            text = f.read()

        pattern = rf"{re.escape(metric_name)}\s*:\s*([0-9.]+)"

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    except Exception:
        pass

    return None


def format_percent(value):
    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


# ============================================================
# REPORT PATHS
# ============================================================

tier1_report = os.path.join(
    METRICS_DIR,
    "tier1_report.txt"
)

tier2_report = os.path.join(
    METRICS_DIR,
    "tier2_report.txt"
)

end_to_end_report = os.path.join(
    METRICS_DIR,
    "end_to_end_report.txt"
)


tier1_accuracy = read_metric(
    tier1_report,
    "Accuracy"
)

tier2_accuracy = read_metric(
    tier2_report,
    "Overall Accuracy"
)

end_to_end_accuracy = read_metric(
    end_to_end_report,
    "Hierarchical System Overall Accuracy"
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "🛡️ NetShield: Hierarchical AI Intrusion Detection System"
)

st.markdown(
    "An end-to-end multi-tiered threat detection "
    "platform for network traffic evaluation."
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("🕹️ Navigation & Controls")

menu = st.sidebar.radio(
    "Go to:",
    [
        "📊 System Dashboard & Metrics",
        "🔍 Traffic Inspector",
    ],
)


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if menu == "📊 System Dashboard & Metrics":

    st.header("📈 Architecture & Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Tier 1 Accuracy",
        format_percent(tier1_accuracy),
        "Normal vs Attack",
    )

    col2.metric(
        "Tier 2 Accuracy",
        format_percent(tier2_accuracy),
        "9 Attack Classes",
    )

    col3.metric(
        "System End-to-End Accuracy",
        format_percent(end_to_end_accuracy),
        "Full Hierarchical Pipeline",
    )

    st.divider()

    # --------------------------------------------------------
    # Additional metrics
    # --------------------------------------------------------

    st.subheader("📊 Model Metrics")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    tier1_auc = read_metric(
        tier1_report,
        "ROC-AUC"
    )

    tier2_macro_f1 = read_metric(
        tier2_report,
        "Macro F1-Score"
    )

    tier2_weighted_f1 = read_metric(
        tier2_report,
        "Weighted F1-Score"
    )

    metric_col1.metric(
        "Tier 1 ROC-AUC",
        format_percent(tier1_auc),
    )

    metric_col2.metric(
        "Tier 2 Macro F1",
        format_percent(tier2_macro_f1),
    )

    metric_col3.metric(
        "Tier 2 Weighted F1",
        format_percent(tier2_weighted_f1),
    )

    st.divider()

    # --------------------------------------------------------
    # Confusion matrices
    # --------------------------------------------------------

    st.subheader("🖼️ Model Confusion Matrices")

    c1, c2 = st.columns(2)

    t1_cm_path = os.path.join(
        FIGURES_DIR,
        "tier1_confusion_matrix.png"
    )

    t2_cm_path = os.path.join(
        FIGURES_DIR,
        "tier2_confusion_matrix.png"
    )

    with c1:

        st.write(
            "**Tier 1 Binary Confusion Matrix**"
        )

        if os.path.exists(t1_cm_path):

            st.image(
                t1_cm_path,
                use_container_width=True
            )

        else:

            st.info(
                "Run Phase 5 to generate "
                "the Tier 1 confusion matrix."
            )

    with c2:

        st.write(
            "**Tier 2 Multiclass Confusion Matrix**"
        )

        if os.path.exists(t2_cm_path):

            st.image(
                t2_cm_path,
                use_container_width=True
            )

        else:

            st.info(
                "Run Phase 6 to generate "
                "the Tier 2 confusion matrix."
            )


# ============================================================
# PAGE 2: TRAFFIC INSPECTOR
# ============================================================

elif menu == "🔍 Traffic Inspector":

    st.header("⚡ Traffic Inspection")

    st.markdown(
        "Test randomly selected network samples "
        "against the trained hierarchical models."
    )

    processed_path = os.path.join(
        DATA_DIR,
        "cleaned_unsw_nb15.parquet"
    )

    if not os.path.exists(processed_path):

        st.warning(
            "⚠️ Cleaned dataset is missing. "
            "Run Phase 4 first."
        )

        st.stop()

    try:

        df = pd.read_parquet(
            processed_path
        )

    except Exception as e:

        st.error(
            f"❌ Failed to load cleaned dataset: {e}"
        )

        st.stop()

    # --------------------------------------------------------
    # Controls
    # --------------------------------------------------------

    sample_size = st.slider(
        "Select number of network samples to inspect:",
        min_value=5,
        max_value=50,
        value=10,
    )

    analyze = st.button(
        "🚀 Analyze Traffic Samples"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    if analyze:

        sample_df = df.sample(
            n=sample_size,
            random_state=np.random.randint(
                0,
                10000
            ),
        ).reset_index(drop=True)

        with st.spinner(
            "Classifying samples via Tier 1 & Tier 2..."
        ):

            final_preds, t1_preds, t1_probas = (
                pipeline.predict(sample_df)
            )

        results_df = pd.DataFrame(
            {
                "Sample ID": np.arange(
                    1,
                    len(sample_df) + 1
                ),

                "Tier 1 Result": [
                    "Attack (1)"
                    if p == 1
                    else "Normal (0)"
                    for p in t1_preds
                ],

                "Attack Probability": [
                    f"{prob * 100:.1f}%"
                    for prob in t1_probas
                ],

                "Final Prediction": final_preds,

                "Actual Category": sample_df[
                    "attack_cat"
                ].values,
            }
        )

        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        st.subheader(
            "📋 Classification Results"
        )

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # Threat summary
        # ----------------------------------------------------

        threat_count = int(
            (final_preds != "Normal").sum()
        )

        normal_count = (
            sample_size - threat_count
        )

        st.divider()

        summary_col1, summary_col2 = st.columns(2)

        summary_col1.metric(
            "Normal Samples",
            normal_count,
        )

        summary_col2.metric(
            "Detected Attacks",
            threat_count,
        )

        if threat_count > 0:

            st.error(
                f"⚠️ Security Alert: "
                f"{threat_count} potential attack(s) "
                f"detected out of "
                f"{sample_size} samples."
            )

        else:

            st.success(
                "✅ All inspected samples "
                "were classified as Normal."
            )