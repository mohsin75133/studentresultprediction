"""Student Result Predictor: a one-page website.

It loads the models saved by train.ipynb. It never trains anything.
The look of the page is in style.css and .streamlit/config.toml.
"""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
MODELS = HERE / "models"

# How each category looks on the page. The icons are Material Symbols names.
CATEGORIES = {
    "Excellent": {"color": "#15803D", "text": "white", "icon": "emoji_events", "range": "CGPA 3.50 to 4.00"},
    "Good": {"color": "#1D4ED8", "text": "white", "icon": "thumb_up", "range": "CGPA 3.00 to 3.49"},
    "Average": {"color": "#FB923C", "text": "#1E293B", "icon": "sentiment_neutral", "range": "CGPA 2.50 to 2.99"},
    "At Risk": {"color": "#B91C1C", "text": "white", "icon": "warning", "range": "CGPA below 2.50"},
}


@st.cache_resource          # load the files once, not on every click
def load_everything():
    info = json.loads((MODELS / "info.json").read_text())
    models = {name: joblib.load(MODELS / file) for name, file in info["models"].items()}
    scores = pd.read_csv(HERE / "results" / "comparison.csv")
    return info, models, scores


def slider(label, name, step=1):
    """A slider that covers the real range found in the dataset."""
    limits = inputs[name]
    return st.slider(label, limits["min"], limits["max"], limits["typical"], step=step)


def show_result(prediction, confidence, model_name):
    """The large card with the best model's answer."""
    look = CATEGORIES[prediction]
    st.html(f"""
        <div class="result" style="background:{look['color']}; color:{look['text']}">
            <span class="icon" aria-hidden="true">{look['icon']}</span>
            <div>
                <div class="result-category">{prediction}</div>
                <div class="result-range">{look['range']}</div>
            </div>
            <div class="result-confidence">
                <div class="result-percent">{confidence:.0f}%</div>
                confidence of the {model_name}, our best model
            </div>
        </div>""")


def model_card(name, prediction, confidence, is_best):
    """One small card for one model. Returns the HTML."""
    look = CATEGORIES[prediction]
    best_line = '<div class="model-best"><span class="icon" aria-hidden="true">star</span>Best model</div>' if is_best else ""
    return f"""
        <div class="model {'best' if is_best else ''}">
            <div class="model-name">{name}</div>
            {best_line}
            <span class="badge" style="background:{look['color']}; color:{look['text']}">{prediction}</span>
            <div class="bottom">
                <div class="bar"><div style="width:{confidence:.0f}%; background:{look['color']}"></div></div>
                <div class="bar-label">{confidence:.0f}% confidence</div>
            </div>
        </div>"""


def accuracy_chart(scores, best_model):
    """Horizontal bars with the percentage on each bar. The best model is darker."""
    is_best = scores["Model"] == best_model
    chart = go.Figure(go.Bar(
        x=scores["Accuracy"] * 100,
        y=scores["Model"],
        orientation="h",
        marker={"color": ["#4F46E5" if best else "#818CF8" for best in is_best], "cornerradius": 8},
        text=[f"<b>{accuracy:.1%}</b>" for accuracy in scores["Accuracy"]],
        textposition="inside",
        insidetextanchor="end",
        textfont={"size": 20, "color": ["white" if best else "#1E293B" for best in is_best]},
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    chart.update_layout(
        height=360, margin={"l": 0, "r": 0, "t": 0, "b": 0}, bargap=0.28,
        plot_bgcolor="white", paper_bgcolor="white",
        font={"family": "Source Sans, sans-serif", "size": 18, "color": "#1E293B"},
        xaxis={"range": [0, 100], "visible": False, "fixedrange": True},
        yaxis={"autorange": "reversed", "fixedrange": True, "ticksuffix": "  ", "automargin": True},
    )
    return chart


st.set_page_config(page_title="Student Result Predictor", page_icon="🎓", layout="wide")
st.html(HERE / "style.css")
info, models, scores = load_everything()
inputs = info["inputs"]

# ---------- The header ----------
st.html("""
    <div class="banner">
        <span class="icon" aria-hidden="true">school</span>
        <div>
            <div class="banner-title" role="heading" aria-level="1">Student Result Predictor</div>
            <div class="banner-subtitle">Predict a student's CGPA category using 5 machine learning models</div>
        </div>
    </div>""")

# ---------- The form ----------
with st.form("student"):
    left, right = st.columns(2, gap="large")
    with left:
        sgpa = slider(":material/analytics: SGPA (previous semester)", "sgpa", step=0.01)
        attendance = slider(":material/event_available: Average class attendance (%)", "attendance")
        study = slider(":material/menu_book: Daily study hours", "study_hours")
    with right:
        social = slider(":material/smartphone: Daily hours on social media", "social_media_hours")
        skill = slider(":material/code: Daily hours on skill development", "skill_hours")
        probation = st.selectbox(":material/gavel: Ever been on probation?", inputs["probation"]["options"])
    clicked = st.form_submit_button("Predict Result", type="primary", width="stretch")

# ---------- The result ----------
if clicked and study + social + skill > 24:
    st.warning("The three daily hours add up to more than 24. Please check them.")
elif clicked:
    # One row with the same column names as in training. The saved models do the preprocessing.
    student = pd.DataFrame([{
        "sgpa": round(sgpa, 2),          # a slider can return 2.8000000000000003 instead of 2.8
        "attendance": attendance,
        "study_hours": study,
        "social_media_hours": social,
        "skill_hours": skill,
        "probation": probation,
    }])

    results = []
    for name, model in models.items():
        chances = model.predict_proba(student)[0]          # one probability for each category
        best_position = chances.argmax()
        results.append((name, model.classes_[best_position], chances[best_position] * 100))

    for name, prediction, confidence in results:
        if name == info["best_model"]:
            show_result(prediction, confidence, name)

    st.subheader("All 5 models", anchor=False)
    cards = [model_card(name, prediction, confidence, name == info["best_model"])
             for name, prediction, confidence in results]
    st.html(f'<div class="models">{"".join(cards)}</div>')

# ---------- The accuracy chart ----------
with st.container(key="chart_card"):
    st.subheader("Accuracy of the 5 models", anchor=False)
    st.plotly_chart(accuracy_chart(scores, info["best_model"]), theme=None, config={"displayModeBar": False})

# ---------- The footer ----------
st.html('<div class="page-footer">Machine Learning Project, Daffodil International University</div>')

# After a prediction, scroll down to the result. This comes last, when the whole page exists.
# The time makes the script new on every click. Without it, Streamlit would run it only once.
if clicked:
    st.html(f"""<script>
        // {time.time()}
        document.querySelector(".result")?.scrollIntoView({{behavior: "smooth"}});
    </script>""", unsafe_allow_javascript=True)
