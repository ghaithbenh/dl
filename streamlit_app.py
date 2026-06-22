import json
from pathlib import Path

import pandas as pd
import streamlit as st

from main import MODEL_DIR, predict_student


BEST_MODEL_PATH = MODEL_DIR / "best_model_1h.json"


st.set_page_config(
    page_title="Academic Early Alert",
    layout="wide",
)


def load_model_summary() -> dict:
    if not BEST_MODEL_PATH.exists():
        return {
            "best_model_name": "Not trained yet",
            "type": "-",
            "test_metrics": {},
        }

    with BEST_MODEL_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_payload() -> dict:
    with st.form("student_profile"):
        left, right = st.columns(2)

        with left:
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", min_value=10, max_value=30, value=18, step=1)
            study_hours = st.number_input("Study hours per week", min_value=0.0, max_value=80.0, value=15.0, step=0.5)
            attendance_rate = st.slider("Attendance rate (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
            parent_education = st.selectbox("Parent education", ["Bachelor", "High School", "Master", "PhD"])
            internet_access = st.selectbox("Internet access", ["Yes", "No"])

        with right:
            extracurricular = st.selectbox("Extracurricular activity", ["No", "Yes"])
            previous_score = st.slider("Previous score", min_value=0.0, max_value=100.0, value=70.0, step=0.1)
            sleep_hours = st.number_input("Average sleep hours", min_value=3.0, max_value=10.0, value=7.0, step=0.1)
            tutoring_sessions = st.number_input("Tutoring sessions", min_value=0, max_value=12, value=2, step=1)
            assignment_completion = st.slider("Assignment completion rate (%)", 0.0, 100.0, 78.0, 0.1)
            motivation_level = st.selectbox("Motivation level", ["Medium", "High", "Low"])
            learning_style = st.selectbox("Learning style", ["Mixed", "Visual", "Reading/Writing", "Practical"])

        submitted = st.form_submit_button("Analyze student profile", use_container_width=True)

    payload = {
        "gender": gender,
        "age": int(age),
        "study_hours_per_week": float(study_hours),
        "attendance_rate": float(attendance_rate),
        "parent_education_level": parent_education,
        "internet_access": internet_access,
        "extracurricular": extracurricular,
        "previous_score": float(previous_score),
        "sleep_hours": float(sleep_hours),
        "tutoring_sessions": float(tutoring_sessions),
        "assignment_completion_rate": float(assignment_completion),
        "motivation_level": motivation_level,
        "learning_style": learning_style,
    }
    return submitted, payload


def render_result(result: dict) -> None:
    probability = float(result["probability"])
    prediction = result["prediction"]
    is_positive = prediction == "Profil favorable"

    st.subheader("Prediction result")
    metric_left, metric_right, metric_third = st.columns(3)
    metric_left.metric("Decision", prediction)
    metric_right.metric("Success probability", f"{probability * 100:.1f}%")
    metric_third.metric("Model", result["model_name"])

    st.progress(max(0, min(100, int(round(probability * 100)))))

    if is_positive:
        st.success("The student profile looks favorable. Continue monitoring and maintain the current support level.")
    else:
        st.warning("This profile should be prioritized for academic support or follow-up.")


def main() -> None:
    summary = load_model_summary()

    st.title("Academic Early Alert System")
    st.caption("Predict student success probability and identify profiles that may need support.")

    with st.sidebar:
        st.header("Model status")
        st.write(f"Selected model: **{summary['best_model_name']}**")
        st.write(f"Model type: **{summary.get('type', '-')}**")

        metrics = summary.get("test_metrics", {})
        if metrics:
            st.divider()
            st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
            st.metric("F1-score", f"{metrics.get('f1_score', 0):.3f}")
            st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

    intro, data_preview = st.columns([1.2, 0.8])
    with intro:
        st.write(
            "Enter the student profile below. The app uses the saved preprocessor and the best model "
            "selected during training."
        )

    with data_preview:
        if BEST_MODEL_PATH.exists():
            st.info("Model artifacts found. The app is ready for prediction.")
        else:
            st.error("No trained model found. Run `python src/train.py --hours 0.01` first.")

    submitted, payload = build_payload()

    if submitted:
        try:
            result = predict_student(payload)
            render_result(result)

            with st.expander("Input profile"):
                st.dataframe(pd.DataFrame([payload]), use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
