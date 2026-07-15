import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import shap
import plotly.graph_objects as go
from datetime import datetime

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
)

PRIMARY_FEATURES = [
    "hba1c", "glucose_postprandial", "glucose_fasting", "diabetes_risk_score",
    "age", "bmi", "physical_activity_minutes_per_week", "waist_to_hip_ratio",
    "triglycerides", "hdl_cholesterol", "systolic_bp", "ldl_cholesterol",
    "diastolic_bp", "insulin_level", "heart_rate",
]

FEATURE_LABELS = {
    "hba1c": "HbA1c (%)",
    "glucose_postprandial": "Glucose - Postprandial (mg/dL)",
    "glucose_fasting": "Glucose - Fasting (mg/dL)",
    "diabetes_risk_score": "Diabetes Risk Score",
    "age": "Age (years)",
    "bmi": "BMI",
    "physical_activity_minutes_per_week": "Physical Activity (min/week)",
    "waist_to_hip_ratio": "Waist-to-Hip Ratio",
    "triglycerides": "Triglycerides (mg/dL)",
    "hdl_cholesterol": "HDL Cholesterol (mg/dL)",
    "systolic_bp": "Systolic BP (mmHg)",
    "ldl_cholesterol": "LDL Cholesterol (mg/dL)",
    "diastolic_bp": "Diastolic BP (mmHg)",
    "insulin_level": "Insulin Level",
    "heart_rate": "Heart Rate (bpm)",
}

# Clinical-style reference bands used only to generate human-readable,
# educational context in the report (not medical advice).
REFERENCE_RANGES = {
    "hba1c": {"direction": "high_bad", "normal_max": 5.7, "high_min": 6.5, "unit": "%"},
    "glucose_fasting": {"direction": "high_bad", "normal_max": 100, "high_min": 126, "unit": " mg/dL"},
    "glucose_postprandial": {"direction": "high_bad", "normal_max": 140, "high_min": 200, "unit": " mg/dL"},
    "bmi": {"direction": "high_bad", "normal_max": 24.9, "high_min": 30, "unit": ""},
    "systolic_bp": {"direction": "high_bad", "normal_max": 120, "high_min": 130, "unit": " mmHg"},
    "diastolic_bp": {"direction": "high_bad", "normal_max": 80, "high_min": 90, "unit": " mmHg"},
    "triglycerides": {"direction": "high_bad", "normal_max": 150, "high_min": 200, "unit": " mg/dL"},
    "ldl_cholesterol": {"direction": "high_bad", "normal_max": 100, "high_min": 160, "unit": " mg/dL"},
    "waist_to_hip_ratio": {"direction": "high_bad", "normal_max": 0.90, "high_min": 0.95, "unit": ""},
    "insulin_level": {"direction": "high_bad", "normal_max": 25, "high_min": 25, "unit": " µIU/mL"},
    "hdl_cholesterol": {"direction": "low_bad", "normal_min": 40, "good_min": 60, "unit": " mg/dL"},
    "physical_activity_minutes_per_week": {"direction": "low_bad", "normal_min": 150, "good_min": 150, "unit": " min/wk"},
    "heart_rate": {"direction": "range", "normal_min": 60, "normal_max": 100, "unit": " bpm"},
    "age": {"direction": "info", "unit": ""},
    "diabetes_risk_score": {"direction": "info", "unit": ""},
}

# Features a patient could realistically act on (used in the what-if simulator)
MODIFIABLE_FEATURES = [
    "hba1c", "glucose_postprandial", "glucose_fasting", "bmi",
    "physical_activity_minutes_per_week", "waist_to_hip_ratio",
    "triglycerides", "hdl_cholesterol", "systolic_bp", "ldl_cholesterol",
    "diastolic_bp", "insulin_level",
]


def classify_value(feature, value):
    """Returns (status_label, color, explanation) for a feature value."""
    ref = REFERENCE_RANGES.get(feature)
    if not ref or ref.get("direction") == "info":
        return "Info", "#6c757d", "contextual factor"

    unit = ref.get("unit", "")
    direction = ref["direction"]

    if direction == "high_bad":
        high_min, normal_max = ref.get("high_min"), ref.get("normal_max")
        if high_min is not None and value >= high_min:
            return "High", "#d62728", f"at/above the high threshold ({high_min:g}{unit})"
        elif normal_max is not None and value > normal_max:
            return "Elevated", "#e0952b", f"above the normal range (<{normal_max:g}{unit})"
        return "Normal", "#2ca02c", f"within the normal range (<{normal_max:g}{unit})"

    if direction == "low_bad":
        normal_min, good_min = ref.get("normal_min"), ref.get("good_min")
        if normal_min is not None and value < normal_min:
            return "Low", "#d62728", f"below the healthy minimum ({normal_min:g}{unit})"
        elif good_min is not None and value < good_min:
            return "Fair", "#e0952b", f"below the optimal level ({good_min:g}{unit})"
        return "Good", "#2ca02c", f"at a healthy level (≥{good_min:g}{unit})"

    if direction == "range":
        lo, hi = ref.get("normal_min"), ref.get("normal_max")
        if lo is not None and hi is not None and (value < lo or value > hi):
            return "Abnormal", "#e0952b", f"outside the typical range ({lo:g}-{hi:g}{unit})"
        return "Normal", "#2ca02c", f"within the typical range ({lo:g}-{hi:g}{unit})"

    return "Info", "#6c757d", ""


# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    # Native XGBoost format - stable across xgboost versions (unlike pickle).
    model = xgb.XGBClassifier()
    model.load_model("best_model_top15.json")
    return model


@st.cache_data
def load_data():
    df = pd.read_csv("diabetes_patients.csv")
    return df


@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)


@st.cache_data
def get_population_stats(df):
    stats = {}
    has_label = "diagnosed_diabetes" in df.columns
    diab = df[df["diagnosed_diabetes"] == 1] if has_label else None
    nondiab = df[df["diagnosed_diabetes"] == 0] if has_label else None
    for f in PRIMARY_FEATURES:
        stats[f] = {
            "diabetic_avg": diab[f].mean() if has_label else np.nan,
            "nondiabetic_avg": nondiab[f].mean() if has_label else np.nan,
            "pop_min": df[f].quantile(0.01),
            "pop_max": df[f].quantile(0.99),
        }
    return stats


def percentile_rank(df, feature, value):
    return float((df[feature] < value).mean() * 100)


model = load_model()
data = load_data()
explainer = get_explainer(model)
pop_stats = get_population_stats(data)

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    h1 {font-weight: 700; letter-spacing: -0.5px;}
    h2, h3 {font-weight: 650;}
    .metric-card {
        background: #ffffff; border: 1px solid #e6e6e6; border-radius: 10px;
        padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .chip {
        display:inline-block; padding: 3px 10px; border-radius: 20px;
        font-size: 0.75rem; font-weight: 600; color: white; margin-left: 6px;
    }
    .insight-card {
        border: 1px solid #ececec; border-radius: 10px; padding: 10px 14px;
        margin-bottom: 8px; background: #fafafa;
    }
    .report-banner-diabetic {
        background: linear-gradient(90deg, #fdecea, #ffffff);
        border-left: 6px solid #d62728; border-radius: 8px; padding: 18px 22px;
    }
    .report-banner-nondiabetic {
        background: linear-gradient(90deg, #eafaf0, #ffffff);
        border-left: 6px solid #2ca02c; border-radius: 8px; padding: 18px 22px;
    }
    .disclaimer {
        font-size: 0.8rem; color: #888; border-top: 1px solid #eee;
        margin-top: 30px; padding-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Sidebar - Patient selector
# ----------------------------------------------------------------------
st.sidebar.title("🩺 Patient Selector")
st.sidebar.markdown("Select a patient to load their record from the dataset.")

patient_ids = data["patient_id"].tolist()
selected_id = st.sidebar.selectbox("Patient ID", patient_ids, index=0)

st.sidebar.markdown("---")
search_box = st.sidebar.text_input("Or jump to a Patient ID directly")
if search_box:
    if search_box in patient_ids:
        selected_id = search_box
    else:
        st.sidebar.error("Patient ID not found in dataset.")

st.sidebar.markdown("---")
predict_clicked = st.sidebar.button(" Predict", use_container_width=True, type="primary")

st.sidebar.markdown("---")
st.sidebar.caption(
    "This tool is for educational / analytical demonstration purposes only "
    "and is not a substitute for professional medical diagnosis."
)

# ----------------------------------------------------------------------
# Main header
# ----------------------------------------------------------------------
st.title("Diabetes Risk Predictor")
# st.caption("Model: XGBoost · Trained on 15 primary clinical features")

patient_row = data[data["patient_id"] == selected_id].iloc[0]
patient_x = patient_row[PRIMARY_FEATURES].to_frame().T.astype(float)

# Persist report across widget reruns (e.g. the what-if sliders below)
if predict_clicked:
    st.session_state["show_report"] = True
    st.session_state["report_patient"] = selected_id

report_ready = (
    st.session_state.get("show_report")
    and st.session_state.get("report_patient") == selected_id
)

tab_record, tab_report = st.tabs(["📋 Patient Record", "📊 Prediction Report"])

# ----------------------------------------------------------------------
# TAB 1 - Patient record
# ----------------------------------------------------------------------
with tab_record:
    st.subheader(f"Patient Record — {selected_id}")

    vital_cols = st.columns(5)
    vital_feats = ["hba1c", "glucose_fasting", "bmi", "systolic_bp", "age"]
    for c, f in zip(vital_cols, vital_feats):
        with c:
            st.markdown(f"""<div class="metric-card">
                <div style="font-size:0.78rem;color:#888;">{FEATURE_LABELS[f]}</div>
                <div style="font-size:1.4rem;font-weight:700;">{patient_row[f]:g}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    display_df = pd.DataFrame({
        "Feature": [FEATURE_LABELS[f] for f in PRIMARY_FEATURES],
        "Value": [patient_row[f] for f in PRIMARY_FEATURES],
    })
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.dataframe(display_df.iloc[:8], hide_index=True, use_container_width=True)
    with col_b:
        st.dataframe(display_df.iloc[8:], hide_index=True, use_container_width=True)

    if "diagnosed_diabetes" in patient_row:
        actual_label = "Diabetic" if patient_row["diagnosed_diabetes"] == 1 else "Non-Diabetic"
        st.caption(f"Recorded label in dataset (for reference only): **{actual_label}**")

    if not report_ready:
        st.info("Click ** Predict** in the sidebar, then open the **Prediction Report** tab.")

# ----------------------------------------------------------------------
# TAB 2 - Prediction report
# ----------------------------------------------------------------------
with tab_report:
    if not report_ready:
        st.info("Select a patient on the left and click **Predict** to generate the report.")
    else:
        pred = int(model.predict(patient_x)[0])
        prob = float(model.predict_proba(patient_x)[0, 1])
        is_diabetic = pred == 1

        # ---------------- Report header / verdict banner ----------------
        banner_class = "report-banner-diabetic" if is_diabetic else "report-banner-nondiabetic"
        verdict_text = "DIABETIC" if is_diabetic else "NON-DIABETIC"
        verdict_color = "#d62728" if is_diabetic else "#2ca02c"

        st.markdown(f"""
        <div class="{banner_class}">
            <div style="font-size:0.8rem;color:#888;">
                Report generated {datetime.now().strftime('%d %b %Y, %H:%M')} · Patient {selected_id}
            </div>
            <div style="font-size:1.7rem;font-weight:800;color:{verdict_color};margin-top:4px;">
                Prediction: {verdict_text}
            </div>
            <div style="font-size:1rem;color:#333;">
                Estimated probability of diabetes: <b>{prob:.1%}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("###")
        gauge_col, summary_col = st.columns([1, 1.4])

        with gauge_col:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                title={"text": "Diabetes Risk"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "darkred" if is_diabetic else "darkgreen"},
                    "steps": [
                        {"range": [0, 40], "color": "#d4f4dd"},
                        {"range": [40, 70], "color": "#fff3cd"},
                        {"range": [70, 100], "color": "#f8d7da"},
                    ],
                },
            ))
            fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

        # ---------------- SHAP contributions (compute once, reuse) ----------------
        shap_values = explainer.shap_values(patient_x)
        if isinstance(shap_values, list):
            sv = np.array(shap_values[1][0])
        else:
            sv = np.array(shap_values).reshape(-1)

        contrib_df = pd.DataFrame({
            "feature": PRIMARY_FEATURES,
            "Feature": [FEATURE_LABELS[f] for f in PRIMARY_FEATURES],
            "Value": [patient_row[f] for f in PRIMARY_FEATURES],
            "Impact": sv,
        })
        top_risk = contrib_df.sort_values("Impact", ascending=False)
        top_protective = contrib_df.sort_values("Impact", ascending=True)

        # ---------------- Executive summary ----------------
        def factor_phrase(row):
            status, _, _ = classify_value(row["feature"], row["Value"])
            return f"{row['Feature']} ({row['Value']:g}, {status})"

        def confidence_phrase(p, diabetic):
            # p = probability of diabetes; distance from the decision boundary
            # towards the predicted class determines how confident the call is.
            certainty = p if diabetic else (1 - p)
            if certainty >= 0.85:
                return "high confidence"
            elif certainty >= 0.65:
                return "moderate confidence"
            else:
                return "borderline confidence — recommend confirmatory testing"

        with summary_col:
            st.markdown("#### Executive Summary")
            if is_diabetic:
                drivers = top_risk[top_risk["Impact"] > 0].head(3)
                driver_txt = ", ".join(factor_phrase(r) for _, r in drivers.iterrows())
                st.markdown(
                    f"The patient with **{selected_id}** is **likely Diabetic**, "
                    f"with **{confidence_phrase(prob, True)}**. This prediction is "
                    f"primarily driven by: **{driver_txt}**. These values are pushing the "
                    f"risk score meaningfully above the population baseline. Clinical follow-up "
                    f"and lifestyle intervention on these specific factors would likely have the "
                    f"largest impact on lowering risk."
                )
            else:
                protectors = top_protective[top_protective["Impact"] < 0].head(3)
                protect_txt = ", ".join(factor_phrase(r) for _, r in protectors.iterrows())
                residual_risk = top_risk[top_risk["Impact"] > 0].head(2)
                st.markdown(
                    f"The patient with **{selected_id}** is **likely Non-Diabetic**, "
                    f"with **{confidence_phrase(prob, False)}**. This is "
                    f"mainly supported by favorable readings in: **{protect_txt}**, which are "
                    f"helping keep the overall risk low."
                )
                if len(residual_risk) and residual_risk.iloc[0]["Impact"] > 0:
                    watch_txt = ", ".join(factor_phrase(r) for _, r in residual_risk.iterrows())
                    st.markdown(f"Still Monitoring factors: **{watch_txt}**.")

        st.markdown("---")

        # ---------------- Key clinical insights ----------------
        st.markdown("#### Key Clinical Insights")
        insight_cols = st.columns(3)
        for i, f in enumerate(PRIMARY_FEATURES):
            status, color, note = classify_value(f, patient_row[f])
            with insight_cols[i % 3]:
                st.markdown(f"""
                <div class="insight-card">
                    <b>{FEATURE_LABELS[f]}</b>
                    <span class="chip" style="background:{color};">{status}</span><br>
                    <span style="font-size:0.85rem;color:#555;">
                        Value: {patient_row[f]:g} — {note}
                    </span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")

        # ---------------- Factor impact chart ----------------
        if is_diabetic:
            st.markdown("#### Factors Driving This Diabetic Prediction")
            st.caption("Bars show how much each feature pushed risk up (red) or down (blue) for this patient.")
        else:
            st.markdown("#### Protective Factors Keeping This Patient Non-Diabetic")
            st.caption("Bars show how much each feature pushed risk down (blue, protective) or up (red) for this patient.")

        plot_df = contrib_df.sort_values("Impact", key=abs, ascending=True)
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in plot_df["Impact"]]
        fig2 = go.Figure(go.Bar(
            x=plot_df["Impact"],
            y=[f"{f} = {v:g}" for f, v in zip(plot_df["Feature"], plot_df["Value"])],
            orientation="h",
            marker_color=colors,
        ))
        fig2.update_layout(
            height=520, margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Impact on prediction (SHAP value)",
            template="plotly_white",
        )
        st.plotly_chart(fig2, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top factors increasing risk:**")
            for _, row in top_risk.head(3).iterrows():
                if row["Impact"] > 0:
                    st.markdown(f"- {row['Feature']} = {row['Value']:g}")
        with c2:
            st.markdown("**Top factors decreasing risk:**")
            for _, row in top_protective.head(3).iterrows():
                if row["Impact"] < 0:
                    st.markdown(f"- {row['Feature']} = {row['Value']:g}")

        st.markdown("---")

        # ---------------- Population comparison ----------------
        st.markdown("#### 📊 Patient vs. Population Averages")
        st.caption("Comparing this patient against average Diabetic and Non-Diabetic patients in the dataset, for the top contributing factors.")

        top_factors = contrib_df.reindex(contrib_df["Impact"].abs().sort_values(ascending=False).index).head(6)
        diab_avg_vals = [pop_stats[f]["diabetic_avg"] for f in top_factors["feature"]]
        nondiab_avg_vals = [pop_stats[f]["nondiabetic_avg"] for f in top_factors["feature"]]

        fig3 = go.Figure()
        fig3.add_bar(name="This Patient", x=top_factors["Feature"], y=top_factors["Value"],
                     marker_color="#4c78a8", text=[f"{v:g}" for v in top_factors["Value"]],
                     textposition="outside")
        fig3.add_bar(name="Avg. Diabetic Patient", x=top_factors["Feature"], y=diab_avg_vals,
                     marker_color="#d62728", text=[f"{v:.1f}" for v in diab_avg_vals],
                     textposition="outside")
        fig3.add_bar(name="Avg. Non-Diabetic Patient", x=top_factors["Feature"], y=nondiab_avg_vals,
                     marker_color="#2ca02c", text=[f"{v:.1f}" for v in nondiab_avg_vals],
                     textposition="outside")
        fig3.update_layout(barmode="group", height=460, template="plotly_white",
                           margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                           uniformtext_minsize=9, uniformtext_mode="hide")
        fig3.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig3, use_container_width=True)

        # ---------------- What-if projection simulator ----------------
        st.markdown("#### Projection Simulator")
        st.caption("Adjust the patient's top modifiable factors to see how the predicted risk would change.")

        sim_candidates = [f for f in contrib_df.reindex(
            contrib_df["Impact"].abs().sort_values(ascending=False).index
        )["feature"] if f in MODIFIABLE_FEATURES][:3]

        sim_values = dict(patient_row[PRIMARY_FEATURES])
        slider_cols = st.columns(len(sim_candidates)) if sim_candidates else []
        for c, f in zip(slider_cols, sim_candidates):
            lo = float(pop_stats[f]["pop_min"])
            hi = float(pop_stats[f]["pop_max"])
            cur = float(patient_row[f])
            cur = min(max(cur, lo), hi)
            with c:
                sim_values[f] = st.slider(
                    FEATURE_LABELS[f], min_value=round(lo, 1), max_value=round(hi, 1),
                    value=round(cur, 1), key=f"sim_{f}_{selected_id}"
                )

        if sim_candidates:
            sim_x = pd.DataFrame([sim_values])[PRIMARY_FEATURES].astype(float)
            sim_prob = float(model.predict_proba(sim_x)[0, 1])
            delta = sim_prob - prob

            m1, m2, m3 = st.columns(3)
            m1.metric("Current Probability", f"{prob:.1%}")
            m2.metric("Projected Probability", f"{sim_prob:.1%}", delta=f"{delta:+.1%}", delta_color="inverse")
            sim_pred = "Diabetic" if sim_prob >= 0.5 else "Non-Diabetic"
            m3.metric("Projected Outcome", sim_pred)
        else:
            st.info("No modifiable top factors available to simulate for this patient.")

        st.markdown(
            '<div class="disclaimer"></div>',
            unsafe_allow_html=True,
        )