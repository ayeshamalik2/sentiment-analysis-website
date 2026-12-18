
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
import plotly.express as px

from pathlib import Path
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="SENTI-X | Social Intelligence Engine",
    page_icon="🤎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ================= LOAD MODEL =================

@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf

try:
    model, tfidf = load_model()
    MODEL_READY = True
except Exception as e:
    MODEL_READY = False
    MODEL_ERROR = str(e)

# ================= PREPROCESSING =================

@st.cache_resource
def load_text_tools():
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = set(stopwords.words("english"))

    words -= {"not", "no", "nor"}
    return PorterStemmer(), words

stemmer, stop_words = load_text_tools()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Standard TweetEval label mapping
labels = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def predict_sentiment(text):
    cleaned = clean_text(text)

    if not cleaned.strip():
        cleaned = "emptytext"

    features = tfidf.transform([cleaned])
    prediction = model.predict(features)[0]

    sentiment = labels.get(int(prediction), str(prediction))

    probabilities = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        probabilities = {
            labels.get(int(label), str(label)): float(prob)
            for label, prob in zip(model.classes_, probs)
        }

    return sentiment, probabilities, cleaned

# ================= DESIGN =================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --white: #FFFFFF;
    --cream: #FBF8F3;
    --beige: #F0E5D9;
    --tan: #C6A98D;
    --brown: #76543E;
    --dark: #3E2B20;
    --muted: #705C4E;
    --border: #E4D6C9;
}

.stApp {
    background: #FFFFFF;
    color: #3E2B20;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

html {
    scroll-behavior: smooth;
}

h1, h2, h3, h4 {
    font-family: 'Playfair Display', serif !important;
    color: #3E2B20 !important;
}

p, label, span, li {
    font-family: 'DM Sans', sans-serif;
}

/* Make normal text readable */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"],
.stCaption {
    color: #705C4E !important;
}

/* Input fields */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background: #FFFFFF !important;
    color: #3E2B20 !important;
    border: 1px solid #C6A98D !important;
    border-radius: 12px !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #8B7869 !important;
    opacity: 1 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #76543E !important;
    color: #FFFFFF !important;
    border: 1px solid #76543E !important;
    border-radius: 30px !important;
    padding: 12px 24px !important;
    font-weight: 700 !important;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #493326 !important;
    border-color: #493326 !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: #FBF8F3 !important;
    border: 1px dashed #B99A7C !important;
    border-radius: 15px !important;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: #493326 !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #FBF8F3 !important;
    border: 1px solid #E4D6C9 !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #493326 !important;
}

/* Header */
.brand {
    font-size: 23px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #3E2B20;
}

.brand span {
    color: #A27C5D;
}

.navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 5px 22px;
    border-bottom: 1px solid #E4D6C9;
    margin-bottom: 30px;
}

/* Hero */
.hero {
    background: linear-gradient(120deg, #FBF8F3, #F0E5D9);
    border: 1px solid #E4D6C9;
    border-radius: 25px;
    padding: 48px 40px;
    min-height: 340px;
}

.eyebrow {
    color: #987354;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 52px;
    line-height: 1.12;
    color: #3E2B20;
    font-weight: 800;
    margin-top: 18px;
}

.hero-title span {
    color: #987354;
}

.hero-description {
    color: #705C4E;
    font-size: 16px;
    line-height: 1.8;
    max-width: 550px;
}

/* Cute robot */
.robot-area {
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 330px;
}

.robot {
    position: relative;
    width: 210px;
    animation: float 3s ease-in-out infinite;
    filter: drop-shadow(0 15px 12px rgba(80,50,30,.15));
}

@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-12px); }
}

.antenna {
    height: 28px;
    width: 7px;
    background: #76543E;
    margin: auto;
    position: relative;
    border-radius: 10px;
}

.antenna:before {
    content: "";
    position: absolute;
    top: -10px;
    left: -5px;
    height: 17px;
    width: 17px;
    border-radius: 50%;
    background: #C6A98D;
    border: 3px solid #76543E;
}

.robot-head {
    width: 175px;
    height: 140px;
    background: linear-gradient(145deg, #FFFFFF, #EADBCB);
    border: 5px solid #76543E;
    border-radius: 42px;
    margin: auto;
    display: flex;
    justify-content: center;
    align-items: center;
    position: relative;
    box-shadow: inset -8px -8px 0 #DCC7B3;
}

.robot-head:before,
.robot-head:after {
    content: "";
    position: absolute;
    top: 48px;
    width: 19px;
    height: 38px;
    background: #C6A98D;
    border: 4px solid #76543E;
    border-radius: 12px;
}

.robot-head:before {
    left: -16px;
}

.robot-head:after {
    right: -16px;
}

.robot-face {
    width: 130px;
    height: 88px;
    background: #493326;
    border-radius: 27px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 22px;
    position: relative;
}

.robot-eye {
    width: 17px;
    height: 23px;
    background: #FFF8E9;
    border-radius: 50%;
    box-shadow: 0 0 9px #FFF0D0;
}

.robot-smile {
    position: absolute;
    width: 27px;
    height: 12px;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    border-bottom: 3px solid #F4D8B8;
    border-radius: 0 0 20px 20px;
}

.robot-cheek {
    position: absolute;
    bottom: 27px;
    width: 13px;
    height: 7px;
    background: #D58E80;
    border-radius: 50%;
}

.robot-cheek.left { left: 12px; }
.robot-cheek.right { right: 12px; }

.robot-body {
    width: 125px;
    height: 75px;
    background: linear-gradient(145deg, #E8D8C7, #C6A98D);
    border: 5px solid #76543E;
    border-radius: 25px;
    margin: 10px auto 0;
    display: flex;
    justify-content: center;
    align-items: center;
    color: #76543E;
    font-size: 27px;
    font-weight: 800;
}

.robot-body span {
    background: #FFF9F2;
    width: 43px;
    height: 43px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #76543E;
}

.robot-shadow {
    width: 130px;
    height: 15px;
    background: rgba(95,68,46,.14);
    border-radius: 50%;
    margin: 12px auto 0;
}

/* Cards */
.stat-card, .feature-card, .panel {
    background: #FFFCF8;
    border: 1px solid #E4D6C9;
    border-radius: 18px;
    padding: 22px;
}

.stat-number {
    font-size: 30px;
    font-weight: 800;
    color: #503725;
}

.stat-label {
    color: #806B5B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.feature-icon {
    font-size: 28px;
}

.feature-title {
    color: #503725;
    font-size: 17px;
    font-weight: 800;
}

.feature-description {
    color: #806B5B;
    font-size: 14px;
    line-height: 1.6;
}

.section-label {
    color: #A17A59;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.section-title {
    color: #3E2B20;
    font-family: 'Playfair Display', serif;
    font-size: 35px;
    font-weight: 800;
}

.result-card {
    background: #F6EEE5;
    border: 1px solid #E4D6C9;
    border-radius: 18px;
    padding: 22px;
}

.sentiment {
    display: inline-block;
    padding: 9px 19px;
    border-radius: 30px;
    font-size: 16px;
    font-weight: 800;
}

.positive {
    background: #E5EEE4;
    color: #3D6845;
}

.neutral {
    background: #F1E5D5;
    color: #795B35;
}

.negative {
    background: #F3E2DE;
    color: #914B3E;
}

.footer {
    border-top: 1px solid #E4D6C9;
    padding: 25px 0;
    color: #806B5B;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)

# ================= NAVBAR =================

st.markdown("""
<div class="navbar">
    <div class="brand">SENTI<span>-X</span></div>
    <div style="color:#76543E;font-weight:700;font-size:12px;">
        INTELLIGENCE &nbsp; · &nbsp; ANALYSIS &nbsp; · &nbsp; INSIGHTS
    </div>
</div>
""", unsafe_allow_html=True)

# ================= HERO =================

left, right = st.columns([1.3, 0.8], vertical_alignment="center")

with left:
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">THE SOCIAL INTELLIGENCE ENGINE</div>
        <div class="hero-title">
            Read between<br>
            the <span>feelings.</span>
        </div>
        <div class="hero-description">
            Turn everyday comments into meaningful insights.
            Discover the emotions behind words with our
            intelligent sentiment analysis system.
        </div>
        <br>
        <div style="color:#987354;font-size:12px;font-weight:800;letter-spacing:2px;">
            THOUGHTFUL AI · CLEAR INSIGHTS · SMARTER DECISIONS
        </div>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="robot-area">
        <div>
            <div class="robot">
                <div class="antenna"></div>
                <div class="robot-head">
                    <div class="robot-face">
                        <div class="robot-eye"></div>
                        <div class="robot-eye"></div>
                        <div class="robot-cheek left"></div>
                        <div class="robot-cheek right"></div>
                        <div class="robot-smile"></div>
                    </div>
                </div>
                <div class="robot-body"><span>S</span></div>
            </div>
            <div class="robot-shadow"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ================= STATS =================

a, b, c = st.columns(3)

with a:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">3</div>
        <div class="stat-label">SENTIMENT CLASSES</div>
    </div>
    """, unsafe_allow_html=True)

with b:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">10K</div>
        <div class="stat-label">TF-IDF FEATURES</div>
    </div>
    """, unsafe_allow_html=True)

with c:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">AI</div>
        <div class="stat-label">TEXT INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ================= MODEL STATUS =================

if MODEL_READY:
    st.success("SENTI-X model is ready.")
else:
    st.error(
        "Model files could not be loaded. "
        "Make sure sentiment_model.pkl and tfidf_vectorizer.pkl "
        "are in the same folder as app.py."
    )

# ================= FEATURES =================

st.markdown("""
<div class="section-label">WHAT YOU CAN DO</div>
<div class="section-title">One workspace. Clearer understanding.</div>
<p>Explore comments, compare opinions and discover useful insights.</p>
""", unsafe_allow_html=True)

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">✦</div>
        <div class="feature-title">Instant Analysis</div>
        <div class="feature-description">
            Discover whether a comment sounds positive,
            neutral or negative.
        </div>
    </div>
    """, unsafe_allow_html=True)

with f2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⇄</div>
        <div class="feature-title">Compare Opinions</div>
        <div class="feature-description">
            Compare two comments and understand
            their predicted emotional tone.
        </div>
    </div>
    """, unsafe_allow_html=True)

with f3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">▤</div>
        <div class="feature-title">Bulk Analysis</div>
        <div class="feature-description">
            Analyse multiple comments from a CSV
            file and download the results.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ================= SINGLE ANALYSER =================

st.markdown("""
<div class="section-label">01 / COMMENT ANALYSER</div>
<div class="section-title">What is the feeling behind the words?</div>
<p>Enter a comment and let SENTI-X analyse its sentiment.</p>
""", unsafe_allow_html=True)

comment = st.text_area(
    "Your comment",
    placeholder="Example: I absolutely love this product. It is amazing!",
    height=130
)

if st.button("Analyse Comment", type="primary"):

    if not comment.strip():
        st.warning("Please enter a comment first.")

    elif MODEL_READY:

        sentiment, probabilities, cleaned = predict_sentiment(comment)

        css_class = sentiment.lower()

        st.markdown(f"""
        <div class="result-card">
            <div class="section-label">ANALYSIS RESULT</div>
            <br>
            <span class="sentiment {css_class}">{sentiment}</span>
            <p style="margin-top:12px;color:#705C4E;">
                SENTI-X has classified the tone of your text.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if probabilities:
            prob_df = pd.DataFrame({
                "Sentiment": list(probabilities.keys()),
                "Score": list(probabilities.values())
            })

            colors = {
                "Positive": "#66816A",
                "Neutral": "#B38B62",
                "Negative": "#A85D4D"
            }

            fig = px.bar(
                prob_df,
                x="Score",
                y="Sentiment",
                orientation="h",
                color="Sentiment",
                color_discrete_map=colors,
                text=prob_df["Score"].map(lambda x: f"{x:.1%}")
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#49382D",
                height=260,
                showlegend=False,
                xaxis_title="Prediction score",
                yaxis_title=""
            )

            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View processed text"):
            st.write("Original comment:")
            st.write(comment)
            st.write("Processed comment:")
            st.code(cleaned)

st.divider()

# ================= COMPARE COMMENTS =================

st.markdown("""
<div class="section-label">02 / SENTIMENT BATTLE</div>
<div class="section-title">Compare two perspectives.</div>
<p>Discover how the model reads two different comments.</p>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    comment_a = st.text_area(
        "Comment A",
        placeholder="Write your first comment...",
        height=110
    )

with col2:
    comment_b = st.text_area(
        "Comment B",
        placeholder="Write your second comment...",
        height=110
    )

if st.button("Compare Comments"):

    if not comment_a.strip() or not comment_b.strip():
        st.warning("Please enter both comments.")

    elif MODEL_READY:

        result_a = predict_sentiment(comment_a)
        result_b = predict_sentiment(comment_b)

        x, y = st.columns(2)

        with x:
            st.markdown("**COMMENT A**")
            st.markdown(
                f'<span class="sentiment {result_a[0].lower()}">{result_a[0]}</span>',
                unsafe_allow_html=True
            )

        with y:
            st.markdown("**COMMENT B**")
            st.markdown(
                f'<span class="sentiment {result_b[0].lower()}">{result_b[0]}</span>',
                unsafe_allow_html=True
            )

        if result_a[0] == result_b[0]:
            st.info("Both comments have the same predicted sentiment.")
        else:
            st.info("The two comments have different predicted sentiments.")

st.divider()


# ================= BULK ANALYSIS =================

from io import BytesIO
from pathlib import Path

st.markdown("""
<div class="section-label">03 / BULK LAB</div>
<div class="section-title">Analyse multiple comments.</div>
<p>Upload CSV, Excel, PDF, Word or text files for sentiment analysis.</p>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload your file",
    type=["csv", "xlsx", "xls", "txt", "pdf", "docx"],
    accept_multiple_files=False
)

def extract_comments(file):
    extension = Path(file.name).suffix.lower()
    content = file.getvalue()

    if extension == ".csv":
        df = pd.read_csv(BytesIO(content))
        return df, None

    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(BytesIO(content))
        return df, None

    elif extension == ".txt":
        text = content.decode("utf-8", errors="ignore")
        comments = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]
        return None, comments

    elif extension == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        comments = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        return None, comments

    elif extension == ".docx":
        from docx import Document

        document = Document(BytesIO(content))

        comments = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        return None, comments

    else:
        raise ValueError("Unsupported file format.")

if uploaded_file:

    try:
        file_df, direct_comments = extract_comments(uploaded_file)

        if file_df is not None:

            text_columns = list(
                file_df.select_dtypes(
                    include=["object", "string"]
                ).columns
            )

            if not text_columns:
                st.warning("No text column found in this file.")

            else:
                selected_column = st.selectbox(
                    "Choose the comment column",
                    text_columns
                )

                if st.button("Run Bulk Analysis"):

                    if MODEL_READY:

                        result_df = file_df.copy()

                        result_df["Predicted Sentiment"] = (
                            result_df[selected_column]
                            .fillna("")
                            .astype(str)
                            .apply(
                                lambda text:
                                predict_sentiment(text)[0]
                                if text.strip()
                                else "Empty"
                            )
                        )

                        st.session_state["bulk_results"] = result_df

        else:

            st.caption(
                f"{len(direct_comments)} text lines extracted."
            )

            if st.button("Run Bulk Analysis"):

                if MODEL_READY:

                    results = []

                    for comment in direct_comments:

                        sentiment, probabilities, cleaned = (
                            predict_sentiment(comment)
                        )

                        results.append({
                            "Comment": comment,
                            "Predicted Sentiment": sentiment
                        })

                    st.session_state["bulk_results"] = (
                        pd.DataFrame(results)
                    )

    except Exception as error:
        st.error(f"File processing error: {error}")

# Display results

if "bulk_results" in st.session_state:

    results = st.session_state["bulk_results"]

    st.subheader("Analysis Results")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    counts = (
        results["Predicted Sentiment"]
        .value_counts()
        .reset_index()
    )

    counts.columns = ["Sentiment", "Count"]

    colors = {
        "Positive": "#66816A",
        "Neutral": "#B38B62",
        "Negative": "#A85D4D"
    }

    counts = counts[
        counts["Sentiment"].isin(colors.keys())
    ]

    if not counts.empty:

        fig = px.pie(
            counts,
            names="Sentiment",
            values="Count",
            hole=0.55,
            color="Sentiment",
            color_discrete_map=colors
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#49382D"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "Download Analysis Results",
        data=csv_data,
        file_name="senti_x_results.csv",
        mime="text/csv"
    )


# ================= DATASET INSIGHTS =================

st.markdown("""
<div class="section-label">04 / MODEL INSIGHTS</div>
<div class="section-title">A closer look at the dataset.</div>
<p>Training dataset distribution across sentiment categories.</p>
""", unsafe_allow_html=True)

dataset = pd.DataFrame({
    "Sentiment": ["Negative", "Neutral", "Positive"],
    "Examples": [7093, 20673, 17849]
})

colors = {
    "Positive": "#66816A",
    "Neutral": "#B38B62",
    "Negative": "#A85D4D"
}

fig = px.bar(
    dataset,
    x="Sentiment",
    y="Examples",
    color="Sentiment",
    color_discrete_map=colors,
    text="Examples"
)

fig.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#49382D",
    showlegend=False,
    yaxis_title="Training examples"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("""
<div class="panel">
    <h3>About the model</h3>
    <p>
        SENTI-X uses TF-IDF to convert text into numerical features
        and Logistic Regression to classify sentiment.
    </p>
    <p><b>Algorithm:</b> Logistic Regression</p>
    <p><b>TF-IDF features:</b> 10,000</p>
    <p><b>Categories:</b> Positive, Neutral and Negative</p>
    <p><b>Dataset:</b> TweetEval Sentiment</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ================= ABOUT =================

st.markdown("""
<div class="section-label">05 / ABOUT SENTI-X</div>
<div class="section-title">Technology with a human touch.</div>
<p>
SENTI-X is a sentiment analysis project designed to make
social media comments easier to understand.
</p>
""", unsafe_allow_html=True)

st.markdown("""
<div class="panel">
    <h3>How SENTI-X works</h3>
    <p>
        First, text is cleaned and prepared. Next, TF-IDF converts
        the words into numerical features. Finally, a trained
        Logistic Regression model predicts the sentiment.
    </p>
    <p><b>Technologies:</b> Python · Streamlit · Scikit-learn ·
    Pandas · Plotly · NLTK</p>
</div>
""", unsafe_allow_html=True)

# ================= FOOTER =================

st.markdown("""
<div class="footer">
    <b style="color:#503725;">SENTI-X</b>
    &nbsp; · &nbsp; The Social Intelligence Engine
    <span style="float:right;">Made to understand the tone behind text.</span>
</div>
""", unsafe_allow_html=True)
