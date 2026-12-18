
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import plotly.express as px
from collections import Counter

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SENTI-X | Social Intelligence Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- THEME ----------------

# ---------------- PREMIUM LIGHT THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background: #f6f7fb;
    color: #20243a;
    font-family: 'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e9eaf2;
}

section[data-testid="stSidebar"] h1 {
    color: #5546c8 !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

section[data-testid="stSidebar"] p {
    color: #73778d;
}

/* Main heading */
.hero {
    background: linear-gradient(120deg, #5145cd, #7667e8 60%, #8e82ed);
    padding: 38px 42px;
    border-radius: 22px;
    margin-bottom: 30px;
    box-shadow: 0 12px 30px rgba(83, 69, 205, 0.15);
}

.hero h1 {
    color: #ffffff !important;
    font-family: 'Manrope', sans-serif;
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-bottom: 5px;
}

.hero p {
    color: #eeedff !important;
    font-size: 15px;
}

/* Headings */
h1, h2, h3 {
    color: #20243a !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 750;
}

h2 {
    letter-spacing: -0.5px;
}

/* Metric cards */
.metric-card {
    background: #ffffff;
    border: 1px solid #ebebf4;
    border-radius: 18px;
    padding: 23px;
    min-height: 120px;
    box-shadow: 0 5px 18px rgba(32, 36, 58, 0.035);
    transition: 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 25px rgba(32, 36, 58, 0.08);
}

.metric-label {
    color: #85899e;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #5546c8;
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #ffffff, #f2f0ff);
    border: 1px solid #e5e0ff;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(85, 70, 200, 0.07);
}

.result-label {
    font-size: 30px;
    font-weight: 800;
    color: #5546c8;
}

/* Buttons */
div.stButton > button {
    background: linear-gradient(100deg, #5948ce, #8170e9);
    color: #ffffff;
    border: none;
    border-radius: 11px;
    min-height: 46px;
    font-weight: 700;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #4535b8;
    color: #ffffff;
    border: none;
    box-shadow: 0 6px 16px rgba(85, 70, 200, 0.2);
}

/* Text inputs */
.stTextArea textarea,
.stTextInput input {
    background: #ffffff !important;
    color: #20243a !important;
    border: 1px solid #dedfed !important;
    border-radius: 12px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 1px solid #7968df !important;
    box-shadow: 0 0 0 2px #eeeaff !important;
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background: #ffffff;
    border-color: #dedfed;
    border-radius: 10px;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    background: #ffffff;
    border: 1px solid #e9eaf2;
    border-radius: 14px;
    padding: 5px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px dashed #b9afea;
    border-radius: 16px;
    padding: 18px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #e9eaf2;
}

/* Sidebar navigation */
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #51546a;
    font-weight: 600;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


   


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_assets():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_assets()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

# ---------------- SENTIMENT LOGIC ----------------

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

COLORS = {
    "Negative": "#ef4444",
    "Neutral": "#f59e0b",
    "Positive": "#22c55e"
}

ICONS = {
    "Negative": "🔴",
    "Neutral": "🟡",
    "Positive": "🟢"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def analyze(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    sentiment = LABELS.get(int(prediction), str(prediction))
    confidence = float(np.max(probabilities)) * 100

    return sentiment, confidence, probabilities, vector

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🧠 SENTI-X")
st.sidebar.caption("SOCIAL INTELLIGENCE ENGINE")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Command Center",
        "AI Analysis Studio",
        "Sentiment Battle Arena",
        "Dataset Intelligence",
        "Intelligence Observatory",
        "Explainable AI Lab",
        "About SENTI-X"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("AI MODEL ONLINE")
st.sidebar.caption("Logistic Regression • TF-IDF")
st.sidebar.caption("10,000 Features • 3 Classes")

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
<h1>🧠 SENTI-X</h1>
<p>THE SOCIAL INTELLIGENCE ENGINE</p>
<p>Transforming social conversations into actionable intelligence.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- COMMAND CENTER ----------------

if page == "Command Center":

    st.subheader("⚡ Intelligence Command Center")
    st.write("Welcome to your AI-powered sentiment analysis platform.")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("AI ALGORITHM", "Logistic Regression"),
        ("FEATURE SPACE", "10,000"),
        ("SENTIMENT CLASSES", "03"),
        ("MODEL STATUS", "ONLINE")
    ]

    for col, (label, value) in zip([c1,c2,c3,c4], metrics):
        col.markdown(f"""
        <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🚀 Platform Capabilities")

    a,b,c = st.columns(3)

    with a:
        st.markdown("#### 🎯 AI Prediction")
        st.write("Analyze social media comments instantly.")

    with b:
        st.markdown("#### 📊 Data Intelligence")
        st.write("Discover sentiment patterns in large datasets.")

    with c:
        st.markdown("#### 🔍 Explainable AI")
        st.write("Explore words contributing to model predictions.")

    st.info("Navigate through the sidebar to explore the intelligence modules.")

# ---------------- SINGLE ANALYSIS ----------------

elif page == "AI Analysis Studio":

    st.subheader("🎯 AI Analysis Studio")
    st.write("Enter a social media comment to discover its sentiment.")

    comment = st.text_area(
        "ENTER YOUR COMMENT",
        placeholder="Example: This product is absolutely amazing!",
        height=150
    )

    if st.button("🚀 ANALYZE SENTIMENT", use_container_width=True):

        if not comment.strip():
            st.warning("Please enter a comment first.")

        else:
            sentiment, confidence, probabilities, vector = analyze(comment)

            st.markdown("### AI Prediction")

            st.markdown(f"""
            <div class="result-card">
            <div class="result-label">{ICONS[sentiment]} {sentiment}</div>
            <p>Model probability score: {confidence:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### Probability Distribution")

            probability_df = pd.DataFrame({
                "Sentiment": [LABELS[int(x)] for x in model.classes_],
                "Probability": probabilities
            })

            fig = px.bar(
                probability_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                color_discrete_map=COLORS,
                range_y=[0,1]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.caption("Probabilities are model scores and are not guaranteed to represent calibrated certainty.")

            st.session_state["last_analysis"] = {
                "comment": comment,
                "sentiment": sentiment,
                "confidence": confidence
            }

# ---------------- BATTLE ARENA ----------------

elif page == "Sentiment Battle Arena":

    st.subheader("⚔️ Sentiment Battle Arena")
    st.write("Compare two comments using the same trained AI model.")

    col1, col2 = st.columns(2)

    with col1:
        text1 = st.text_area("COMMENT A", height=150)

    with col2:
        text2 = st.text_area("COMMENT B", height=150)

    if st.button("⚡ START SENTIMENT BATTLE", use_container_width=True):

        if not text1.strip() or not text2.strip():
            st.warning("Enter both comments.")

        else:
            s1, p1, _, _ = analyze(text1)
            s2, p2, _, _ = analyze(text2)

            a,b = st.columns(2)

            with a:
                st.markdown(f"""
                <div class="result-card">
                <h3>COMMENT A</h3>
                <div class="result-label">{ICONS[s1]} {s1}</div>
                <p>Model probability: {p1:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            with b:
                st.markdown(f"""
                <div class="result-card">
                <h3>COMMENT B</h3>
                <div class="result-label">{ICONS[s2]} {s2}</div>
                <p>Model probability: {p2:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### Comparison")

            if s1 == s2:
                st.info("Both comments have the same predicted sentiment.")
            else:
                st.success(f"Comment A is {s1}; Comment B is {s2}.")

# ---------------- DATASET INTELLIGENCE ----------------

elif page == "Dataset Intelligence":

    st.subheader("📁 Dataset Intelligence")
    st.write("Upload a CSV file containing social media comments.")

    uploaded_file = st.file_uploader("UPLOAD CSV DATASET", type=["csv"])

    if uploaded_file:

        try:
            df = pd.read_csv(uploaded_file)

            st.write("### Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            text_column = st.selectbox(
                "Select the comment/text column",
                df.columns
            )

            if st.button("🚀 ANALYZE DATASET", use_container_width=True):

                working = df.copy()
                working[text_column] = working[text_column].fillna("").astype(str)

                valid = working[text_column].str.strip().ne("")
                results = []

                progress = st.progress(0)
                total = int(valid.sum())

                for i, text in enumerate(working[text_column]):
                    if text.strip():
                        sentiment, confidence, _, _ = analyze(text)
                        results.append((sentiment, confidence))
                    else:
                        results.append(("Empty", np.nan))

                    progress.progress((i+1)/len(working))

                working["Predicted Sentiment"] = [x[0] for x in results]
                working["Model Probability (%)"] = [
                    round(x[1],2) if pd.notna(x[1]) else np.nan
                    for x in results
                ]

                st.session_state["bulk_results"] = working

                st.success(f"Analysis completed for {total:,} comments.")

        except Exception as e:
            st.error(f"Could not process CSV: {e}")

    if "bulk_results" in st.session_state:

        result_df = st.session_state["bulk_results"]

        st.markdown("### Analysis Results")
        st.dataframe(result_df, use_container_width=True)

        counts = result_df["Predicted Sentiment"].value_counts()

        fig = px.pie(
            values=counts.values,
            names=counts.index,
            hole=0.55,
            color=counts.index,
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ DOWNLOAD ANALYSIS REPORT",
            data=csv,
            file_name="senti_x_analysis.csv",
            mime="text/csv",
            use_container_width=True
        )

# ---------------- OBSERVATORY ----------------

elif page == "Intelligence Observatory":

    st.subheader("📊 Intelligence Observatory")

    if "bulk_results" not in st.session_state:
        st.info("Upload and analyze a CSV dataset first to activate this dashboard.")
    else:
        df = st.session_state["bulk_results"]
        counts = df["Predicted Sentiment"].value_counts()

        c1,c2,c3 = st.columns(3)

        for col, label in zip(
            [c1,c2,c3],
            ["Negative","Neutral","Positive"]
        ):
            col.metric(label, int(counts.get(label,0)))

        fig = px.bar(
            x=counts.index,
            y=counts.values,
            labels={"x":"Sentiment","y":"Number of comments"},
            color=counts.index,
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Most Common Words")

        text_columns = [
            c for c in df.columns
            if c not in ["Predicted Sentiment","Model Probability (%)"]
        ]

        if text_columns:
            combined = " ".join(
                df[text_columns[0]].fillna("").astype(str).tolist()
            )

            words = re.findall(r"\b[a-zA-Z]{3,}\b", combined.lower())
            common = Counter(words).most_common(15)

            if common:
                word_df = pd.DataFrame(common, columns=["Word","Frequency"])

                fig = px.bar(
                    word_df,
                    x="Frequency",
                    y="Word",
                    orientation="h"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig, use_container_width=True)

# ---------------- EXPLAINABLE AI ----------------

elif page == "Explainable AI Lab":

    st.subheader("🔍 Explainable AI Laboratory")
    st.write("Explore which words contributed most to a Logistic Regression prediction.")

    explanation_text = st.text_area(
        "Enter a comment for explanation",
        placeholder="I absolutely love this amazing product!"
    )

    if st.button("🧠 EXPLAIN PREDICTION", use_container_width=True):

        if not explanation_text.strip():
            st.warning("Enter a comment first.")

        else:
            sentiment, confidence, probabilities, vector = analyze(explanation_text)

            class_index = list(model.classes_).index(
                model.predict(vector)[0]
            )

            coefficients = model.coef_[class_index]
            contributions = vector.toarray()[0] * coefficients

            feature_names = np.array(vectorizer.get_feature_names_out())

            used = np.where(vector.toarray()[0] != 0)[0]

            explanation = pd.DataFrame({
                "Word / Feature": feature_names[used],
                "Contribution": contributions[used]
            })

            explanation["Direction"] = np.where(
                explanation["Contribution"] >= 0,
                "Supports predicted class",
                "Opposes predicted class"
            )

            explanation = explanation.sort_values(
                "Contribution",
                key=abs,
                ascending=False
            ).head(15)

            st.success(f"Prediction: {sentiment} ({confidence:.2f}% model probability)")

            if explanation.empty:
                st.info("No recognized TF-IDF features were found in this comment.")
            else:
                fig = px.bar(
                    explanation.sort_values("Contribution"),
                    x="Contribution",
                    y="Word / Feature",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={
                        "Supports predicted class":"#22c55e",
                        "Opposes predicted class":"#ef4444"
                    }
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "These are linear TF-IDF feature contributions for the predicted class, "
                    "not causal explanations."
                )

# ---------------- ABOUT ----------------

elif page == "About SENTI-X":

    st.subheader("🧬 About SENTI-X")

    st.markdown("""
    SENTI-X is a machine-learning-based social media sentiment
    analysis platform.

    ### AI Architecture

    - Algorithm: Logistic Regression
    - Feature extraction: TF-IDF
    - Feature space: 10,000 features
    - Classification: Three sentiment classes

    ### Sentiment Categories

    - 🔴 Negative
    - 🟡 Neutral
    - 🟢 Positive

    ### Technologies

    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - Plotly
    - Joblib

    ### Project Goal

    Convert unstructured social media comments into useful
    sentiment insights using machine learning.
    """)

st.sidebar.markdown("---")
st.sidebar.caption("SENTI-X | AI Research Project")
st.sidebar.caption("Powered by Machine Learning")
