
import streamlit as st
import joblib
import re
import nltk
import pandas as pd
import plotly.express as px

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SentiAI | Premium Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PREMIUM CSS DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
    radial-gradient(ellipse at 10% 0%, #292052 0%, transparent 35%),
    linear-gradient(135deg, #0B1020, #11182D 60%, #17152E);
    color: #F8FAFC;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #11172A;
    border-right: 1px solid #303651;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

.main-title {
    font-size: 43px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1.5px;
}

.gradient-text {
    background: linear-gradient(90deg,#A78BFA,#60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #A5B0CC;
    font-size: 15px;
}

.glass-card {
    background: linear-gradient(
        135deg,
        rgba(43,51,88,0.85),
        rgba(25,32,57,0.95)
    );
    border: 1px solid rgba(167,139,250,0.23);
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 15px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.15);
}

.metric-label {
    color: #A5B0CC;
    font-size: 13px;
}

.metric-value {
    color: white;
    font-size: 30px;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(90deg,#7856E8,#4F75E8);
    color: white;
    border: none;
    border-radius: 11px;
    height: 48px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    border: 1px solid #B9A7FF;
    color: white;
    transform: translateY(-2px);
}

.stTextArea textarea {
    background: #151D34;
    color: white;
    border: 1px solid #414B70;
    border-radius: 12px;
}

.stTextArea textarea:focus {
    border-color: #A78BFA;
}

div[data-testid="stMetric"] {
    background: #1A2340;
    border: 1px solid #353F62;
    border-radius: 15px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #B7C2DE;
}

div[data-testid="stMetricValue"] {
    color: white;
}

h1, h2, h3 {
    color: #FFFFFF;
}

.stTabs [data-baseweb="tab"] {
    color: #C7D2FE;
}

hr {
    border-color: #343B5A;
}

.footer {
    text-align: center;
    color: #8290B1;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


try:
    model, tfidf = load_model()
    model_ready = True

except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()

# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

stop_words = set(stopwords.words("english"))
stop_words -= {"not", "no", "nor"}

stemmer = PorterStemmer()

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    tokens = word_tokenize(text)

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)

# ==========================================
# 5. SENTIMENT PREDICTION
# ==========================================

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def analyze_sentiment(comment):

    cleaned = preprocess_text(comment)

    if not cleaned.strip():
        return None

    vector = tfidf.transform([cleaned])

    prediction = int(model.predict(vector)[0])

    sentiment = LABELS.get(
        prediction,
        f"Class {prediction}"
    )

    probabilities = model.predict_proba(vector)[0]

    # Confidence of predicted class
    confidence = max(probabilities) * 100

    return {
        "Comment": comment,
        "Sentiment": sentiment,
        "Confidence": round(confidence, 2)
    }

# ==========================================
# 6. SESSION HISTORY
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 25px 0;">
        <h1 style="font-size:30px;margin:0;">
            🧠 SENTI<span style="color:#A78BFA;">AI</span>
        </h1>
        <p style="color:#8FA0C5;font-size:12px;">
            PREMIUM INTELLIGENCE PLATFORM
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔍 Single Analysis",
            "📁 Bulk Analysis",
            "📊 Analytics",
            "🤖 About Model"
        ]
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    st.success("AI Model Loaded")

    st.caption("Algorithm: Logistic Regression")
    st.caption("Features: TF-IDF")
    st.caption("Classification: 3 Classes")

    st.markdown("---")

    st.caption("SentiAI Version 2.0")

# ==========================================
# 8. HEADER
# ==========================================

st.markdown("""
<div class="main-title">
    SentiAI <span class="gradient-text">Intelligence</span>
</div>

<div class="subtitle">
    Advanced Social Media Sentiment Analysis Platform
    &nbsp; • &nbsp; Machine Learning Powered
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# 9. DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.markdown("## ✨ Welcome to SentiAI")

    st.markdown("""
    <p style="color:#A5B0CC;">
    Transform social media comments into meaningful
    sentiment insights with artificial intelligence.
    </p>
    """, unsafe_allow_html=True)

    history = pd.DataFrame(st.session_state.history)

    total = len(history)

    if total:
        positive = int(
            (history["Sentiment"] == "Positive").sum()
        )

        negative = int(
            (history["Sentiment"] == "Negative").sum()
        )

        neutral = int(
            (history["Sentiment"] == "Neutral").sum()
        )

    else:
        positive = negative = neutral = 0

    st.markdown("### 📈 Analysis Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Analyzed", total)
    c2.metric("😊 Positive", positive)
    c3.metric("😠 Negative", negative)
    c4.metric("😐 Neutral", neutral)

    st.markdown("### 🚀 Quick Analysis")

    quick_comment = st.text_area(
        "Enter a comment to analyze",
        placeholder="I absolutely love this product!",
        height=110,
        key="dashboard_input"
    )

    if st.button("✨ Analyze Now", key="dashboard_button"):

        if not quick_comment.strip():
            st.warning("Please enter a comment.")

        else:
            result = analyze_sentiment(quick_comment)

            if result:
                st.session_state.history.append(result)

                st.session_state.last_result = result

                st.rerun()

            else:
                st.warning("Please enter meaningful text.")

    if "last_result" in st.session_state:

        result = st.session_state.last_result

        st.markdown("### Latest Prediction")

        if result["Sentiment"] == "Positive":
            st.success("😊 Positive Sentiment")

        elif result["Sentiment"] == "Negative":
            st.error("😠 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        st.metric(
            "Confidence Score",
            f'{result["Confidence"]}%'
        )

# ==========================================
# 10. SINGLE ANALYSIS
# ==========================================

elif page == "🔍 Single Analysis":

    st.markdown("## 🔍 Intelligent Comment Analysis")

    st.caption(
        "Enter a social media comment to identify its sentiment."
    )

    comment = st.text_area(
        "Your Comment",
        height=160,
        placeholder="Write your comment here..."
    )

    if st.button("✨ ANALYZE SENTIMENT"):

        if not comment.strip():
            st.warning("Please enter a comment.")

        else:

            result = analyze_sentiment(comment)

            if result is None:
                st.warning("Please enter meaningful English text.")

            else:

                st.session_state.history.append(result)

                st.markdown("### 🎯 Prediction Result")

                sentiment = result["Sentiment"]

                if sentiment == "Positive":
                    st.success("😊 POSITIVE SENTIMENT")

                elif sentiment == "Negative":
                    st.error("😠 NEGATIVE SENTIMENT")

                else:
                    st.info("😐 NEUTRAL SENTIMENT")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Confidence",
                    f'{result["Confidence"]}%'
                )

                col2.metric(
                    "Predicted Category",
                    sentiment
                )

                st.progress(result["Confidence"] / 100)

                st.markdown("### Original Comment")

                st.write(comment)

# ==========================================
# 11. BULK ANALYSIS
# ==========================================

elif page == "📁 Bulk Analysis":

    st.markdown("## 📁 Bulk Comment Analysis")

    st.write(
        "Upload a CSV dataset containing social media comments."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file:

        try:
            data = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.markdown("### Dataset Preview")

            st.dataframe(
                data.head(10),
                use_container_width=True
            )

            column = st.selectbox(
                "Select the comment column",
                data.columns
            )

            if st.button("🚀 ANALYZE DATASET"):

                results = []

                comments = data[column].fillna("").astype(str)

                progress = st.progress(0)

                for i, comment in enumerate(comments):

                    if comment.strip():

                        result = analyze_sentiment(comment)

                        if result:
                            results.append(result)

                    progress.progress(
                        (i + 1) / len(comments)
                    )

                if results:

                    result_df = pd.DataFrame(results)

                    st.session_state.history.extend(results)

                    st.success(
                        f"Successfully analyzed {len(results)} comments!"
                    )

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "⬇ Download Analysis Report",
                        result_df.to_csv(index=False),
                        file_name="SentiAI_Report.csv",
                        mime="text/csv"
                    )

                else:
                    st.warning("No valid comments were found.")

        except Exception as e:
            st.error("Unable to read this CSV file.")
            st.exception(e)

# ==========================================
# 12. ANALYTICS
# ==========================================

elif page == "📊 Analytics":

    st.markdown("## 📊 Sentiment Intelligence Analytics")

    history = pd.DataFrame(st.session_state.history)

    if history.empty:

        st.info(
            "No analysis data available. "
            "Analyze comments first to generate charts."
        )

    else:

        counts = (
            history["Sentiment"]
            .value_counts()
            .reindex(
                ["Positive", "Neutral", "Negative"],
                fill_value=0
            )
            .reset_index()
        )

        counts.columns = ["Sentiment", "Count"]

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                counts,
                names="Sentiment",
                values="Count",
                hole=0.55,
                title="Sentiment Distribution",
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#34D399",
                    "Neutral": "#FBBF24",
                    "Negative": "#F87171"
                }
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig2 = px.bar(
                counts,
                x="Sentiment",
                y="Count",
                title="Sentiment Comparison",
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#34D399",
                    "Neutral": "#FBBF24",
                    "Negative": "#F87171"
                }
            )

            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.markdown("### 📋 Analysis History")

        st.dataframe(
            history,
            use_container_width=True
        )

        st.download_button(
            "⬇ Download Complete Report",
            history.to_csv(index=False),
            file_name="SentiAI_Complete_Report.csv",
            mime="text/csv"
        )

        if st.button("Clear Analysis History"):

            st.session_state.history = []

            if "last_result" in st.session_state:
                del st.session_state.last_result

            st.rerun()

# ==========================================
# 13. MODEL INFORMATION
# ==========================================

elif page == "🤖 About Model":

    st.markdown("## 🤖 About SentiAI Technology")

    st.markdown("""
    SentiAI is a machine-learning-based sentiment
    classification system designed to understand
    opinions expressed in social media comments.
    """)

    c1, c2 = st.columns(2)

    c1.metric("ML Algorithm", "Logistic Regression")
    c2.metric("Feature Extraction", "TF-IDF")

    st.markdown("### 🎯 Sentiment Categories")

    a, b, c = st.columns(3)

    a.success("😊 Positive")
    b.info("😐 Neutral")
    c.error("😠 Negative")

    st.markdown("### ⚙️ Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Scikit-learn
    - NLTK
    - Pandas
    - Plotly
    - TF-IDF Vectorization
    """)

    st.markdown("### 🔬 Machine Learning Workflow")

    st.markdown("""
    1. Social media comment collection
    2. Text preprocessing
    3. TF-IDF feature extraction
    4. Logistic Regression classification
    5. Sentiment prediction
    6. Result visualization
    """)

# ==========================================
# 14. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    🧠 SENTIAI PREMIUM INTELLIGENCE
    <br><br>
    Powered by Machine Learning & Natural Language Processing
    <br>
    Academic Project • Version 2.0
</div>
""", unsafe_allow_html=True)
