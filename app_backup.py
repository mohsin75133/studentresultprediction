"""Student Result Predictor: a one-page website.

It loads the models saved by train.ipynb. It never trains anything.
"""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODELS = HERE / "models"
COLORS = {"Excellent": "#0b7a1e", "Good": "#1d5fc4", "Average": "#c25700", "At Risk": "#c62828"}
DOTS = {"Excellent": "🟢", "Good": "🔵", "Average": "🟠", "At Risk": "🔴"}


@st.cache_resource          # load the files once, not on every click
def load_everything():
    info = json.loads((MODELS / "info.json").read_text())
    models = {name: joblib.load(MODELS / file) for name, file in info["models"].items()}
    scores = pd.read_csv(HERE / "results" / "comparison.csv")
    return info, models, scores


st.set_page_config(page_title="Student Result Predictor", page_icon="🎓")
info, models, scores = load_everything()
inputs = info["inputs"]


def number_box(label, name, step=1):
    """A number field that only accepts the real range found in the dataset."""
    limits = inputs[name]
    return st.number_input(label, limits["min"], limits["max"], limits["typical"], step=step)


st.title("Student Result Predictor")

# ---------- The form ----------
with st.form("student"):
    left, right = st.columns(2)          # one pair of columns per row keeps the order right on a phone
    with left:
        sgpa = number_box("SGPA (previous semester)", "sgpa", step=0.01)
    with right:
        attendance = number_box("Average class attendance (%)", "attendance")

    left, right = st.columns(2)
    with left:
        study = number_box("Daily study hours", "study_hours")
    with right:
        social = number_box("Daily hours on social media", "social_media_hours")

    left, right = st.columns(2)
    with left:
        skill = number_box("Daily hours on skill development", "skill_hours")
    with right:
        probation = st.selectbox("Ever been on probation?", inputs["probation"]["options"])

    clicked = st.form_submit_button("Predict Result", type="primary", width="stretch")

# ---------- The result ----------
if clicked and study + social + skill > 24:
    st.warning("The three daily hours add up to more than 24. Please check them.")
elif clicked:
    # One row with the same column names as in training. The saved models do the preprocessing.
    student = pd.DataFrame([{
        "sgpa": sgpa,
        "attendance": attendance,
        "study_hours": study,
        "social_media_hours": social,
        "skill_hours": skill,
        "probation": probation,
    }])

    rows = []
    for name, model in models.items():
        chances = model.predict_proba(student)[0]          # one probability for each category
        best_position = chances.argmax()
        rows.append({"Model": name, "Prediction": model.classes_[best_position],
                     "Confidence": chances[best_position] * 100})
    results = pd.DataFrame(rows)

    best = results[results["Model"] == info["best_model"]].iloc[0]
    st.markdown(
        f"""<div style="background:{COLORS[best['Prediction']]}; color:white; text-align:center; padding:1.2rem; border-radius:0.75rem; margin-bottom:1rem">
        <div style="font-size:4rem; font-weight:800; line-height:1.1">{best['Prediction']}</div>
        <div style="font-size:1.2rem">Confidence: {best['Confidence']:.0f}% ({best['Model']}, our best model)</div>
        </div>""",
        unsafe_allow_html=True)

    st.subheader("All 5 models")
    results["Prediction"] = [f"{DOTS[category]} {category}" for category in results["Prediction"]]
    st.dataframe(
        results, hide_index=True, width="stretch",
        column_config={"Confidence": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})

# ---------- The accuracy chart ----------
st.subheader("Accuracy of the 5 models")
base = alt.Chart(scores).encode(
    x=alt.X("Accuracy", scale=alt.Scale(domain=[0, 1]), axis=None),       # the bars carry their own numbers
    y=alt.Y("Model", title=None, sort=None, axis=alt.Axis(labelLimit=200)),
    tooltip=["Model", alt.Tooltip("Accuracy", format=".1%")],
)
bars = base.mark_bar(color="#257de0", size=24, cornerRadiusEnd=4)
labels = base.mark_text(align="left", dx=6, fontSize=14).encode(text=alt.Text("Accuracy", format=".1%"))
st.altair_chart(bars + labels, height=240)
