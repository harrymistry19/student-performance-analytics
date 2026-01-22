import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# -------------------------------------------------
# Page Setup
# -------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analytics",
    layout="wide"
)

st.title("📊 Student Performance Analytics Platform")
st.caption("EDA • Feature Engineering • Explainable ML • What-If Analysis")

# -------------------------------------------------
# Upload / Load Data
# -------------------------------------------------
st.sidebar.header("📂 Dataset Control")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV (same format)",
    type=["csv"]
)

@st.cache_data
def load_data(file=None):
    if file:
        return pd.read_csv(file)
    return pd.read_csv("students.csv")

df = load_data(uploaded_file)

# -------------------------------------------------
# Feature Engineering
# -------------------------------------------------
df["average_score"] = (
    df["math_score"] +
    df["reading_score"] +
    df["writing_score"]
) / 3

# -------------------------------------------------
# Sidebar Filters
# -------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("🔎 Filters")

gender_filter = st.sidebar.multiselect(
    "Gender",
    options=df["gender"].unique(),
    default=df["gender"].unique()
)

df = df[df["gender"].isin(gender_filter)]

# -------------------------------------------------
# KPI METRICS
# -------------------------------------------------
Q1 = df["math_score"].quantile(0.25)
Q3 = df["math_score"].quantile(0.75)
IQR = Q3 - Q1

outliers = df[
    (df["math_score"] < Q1 - 1.5 * IQR) |
    (df["math_score"] > Q3 + 1.5 * IQR)
]

col1, col2, col3, col4 = st.columns(4)

col1.metric("🎓 Avg Score", f"{df['average_score'].mean():.2f}")
col2.metric("⏱ Avg Study Hours", f"{df['study_hours'].mean():.2f}")
col3.metric("🏆 Top Score", df["average_score"].max())
col4.metric("🚨 Outliers", len(outliers))

st.markdown("---")

# -------------------------------------------------
# TABS
# -------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📄 Data", "📊 EDA", "🔥 Insights", "🤖 Prediction"]
)

# ---------------- TAB 1 ----------------
with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df)

# ---------------- TAB 2 ----------------
with tab2:
    st.subheader("Score Distribution")
    fig, ax = plt.subplots()
    df[["math_score", "reading_score", "writing_score"]].hist(ax=ax)
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        df[
            ["math_score", "reading_score",
             "writing_score", "study_hours", "average_score"]
        ].corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)

# ---------------- TAB 3 ----------------
with tab3:
    st.subheader("Automated Insights")

    if df["average_score"].mean() > 75:
        st.success("📈 Overall performance is strong.")
    else:
        st.warning("📉 Performance needs improvement.")

    if df["study_hours"].corr(df["average_score"]) > 0.6:
        st.info("📚 Study hours strongly influence performance.")

    st.subheader("Detected Outliers")
    st.dataframe(outliers)

# ---------------- TAB 4 ----------------
with tab4:
    st.subheader("Explainable ML Prediction")

    X = df[["study_hours"]]
    y = df["average_score"]

    model = LinearRegression()
    model.fit(X, y)

    hours = st.slider("Study Hours", 0, 10, 3)
    prediction = model.predict([[hours]])

    st.success(f"📌 Predicted Average Score: {prediction[0]:.2f}")

    st.caption(
        f"📈 Each extra study hour increases score by "
        f"{model.coef_[0]:.2f} points"
    )

    st.subheader("What-If Analysis")

    colA, colB = st.columns(2)
    h1 = colA.slider("Scenario A Hours", 0, 10, 2)
    h2 = colB.slider("Scenario B Hours", 0, 10, 5)

    p1 = model.predict([[h1]])[0]
    p2 = model.predict([[h2]])[0]

    st.write(f"Scenario A Score: **{p1:.2f}**")
    st.write(f"Scenario B Score: **{p2:.2f}**")

# -------------------------------------------------
# Download Cleaned Data
# -------------------------------------------------
st.markdown("---")
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Cleaned Dataset",
    csv,
    "students_cleaned.csv",
    "text/csv"
)

st.caption("🚀 Day-1 Elite AI/Data Science Project")
