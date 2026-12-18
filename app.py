
import re
import html
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from nltk.tokenize import TweetTokenizer
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SENTI-X | Social Intelligence Engine",
    page_icon="🤎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# COLOURS AND DESIGN
# --------------------------------------------------

BG = "#FFFFFF"
CREAM = "#FAF7F2"
BEIGE = "#EFE5D8"
TAN = "#D5B99C"
BROWN = "#75513B"
DARK = "#38271F"
MUTED = "#927D6C"
GREEN = "#788B70"
RED = "#B66D5B"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #FFFFFF;
    color: #38271F;
}

header[data-testid="stHeader"] {
    background: rgba(255,255,255,0.95);
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    color: #38271F !important;
}

h1, h2 {
    font-family: 'Playfair Display', serif !important;
}

p, label, li {
    color: #755F50;
}

a {
    color: #75513B !important;
    text-decoration: none;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #EFE5D8;
    border-radius: 18px;
}

.stTextArea textarea, .stTextInput input {
    border: 1px solid #DCCBB8 !important;
    border-radius: 12px !important;
    background: #FFFCF8 !important;
    color: #38271F !important;
}

.stButton button, .stDownloadButton button {
    background: #75513B;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1.3rem;
    font-weight: 700;
    transition: 0.2s;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #38271F;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #FAF7F2;
    border: 1px solid #EFE5D8;
    padding: 18px;
    border-radius: 16px;
}

div[data-testid="stMetricValue"] {
    color: #75513B;
}

hr {
    border-color: #EFE5D8;
}

section[data-testid="stSidebar"] {
    background: #FAF7F2;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.robot-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 18px;
}

.robot {
    width: 230px;
    height: 255px;
    position: relative;
    animation: float 3s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-12px); }
}

.robot-antenna {
    width: 7px;
    height: 27px;
    background: #B89572;
    position: absolute;
    top: 0;
    left: 111px;
    border-radius: 10px;
}

.robot-antenna:after {
    content: '';
    width: 17px;
    height: 17px;
    background: #B89572;
    border-radius: 50%;
    position: absolute;
    top: -12px;
    left: -5px;
}

.robot-head {
    position: absolute;
    top: 23px;
    left: 23px;
    width: 184px;
    height: 142px;
    background: linear-gradient(145deg, #FFFDF9, #EADBC9);
    border: 5px solid #9B7556;
    border-radius: 48px 48px 42px 42px;
    box-shadow: 0 12px 25px #75513B20;
}

.robot-ear {
    position: absolute;
    top: 75px;
    width: 20px;
    height: 42px;
    background: #B89572;
    border-radius: 12px;
}

.robot-ear.left { left: 8px; }
.robot-ear.right { right: 8px; }

.robot-eye {
    position: absolute;
    top: 48px;
    width: 18px;
    height: 23px;
    background: #513A2C;
    border-radius: 50%;
}

.robot-eye.left { left: 43px; }
.robot-eye.right { right: 43px; }

.robot-cheek {
    position: absolute;
    top: 83px;
    width: 23px;
    height: 11px;
    background: #DFAF9B;
    border-radius: 50%;
    opacity: 0.8;
}

.robot-cheek.left { left: 20px; }
.robot-cheek.right { right: 20px; }

.robot-smile {
    position: absolute;
    top: 77px;
    left: 75px;
    width: 28px;
    height: 14px;
    border-bottom: 4px solid #75513B;
    border-radius: 0 0 25px 25px;
}

.robot-body {
    position: absolute;
    top: 175px;
    left: 60px;
    width: 110px;
    height: 67px;
    background: linear-gradient(145deg, #F5EBDD, #D7BFA6);
    border: 4px solid #9B7556;
    border-radius: 28px;
    box-shadow: 0 9px 20px #75513B18;
}

.robot-heart {
    position: absolute;
    top: 18px;
    left: 42px;
    font-size: 22px;
}

.robot-arm {
    position: absolute;
    top: 188px;
    width: 23px;
    height: 47px;
    background: #EADBC9;
    border: 4px solid #9B7556;
    border-radius: 15px;
}

.robot-arm.left { left: 36px; transform: rotate(20deg); }
.robot-arm.right { right: 36px; transform: rotate(-20deg); }

.robot-foot {
    position: absolute;
    top: 235px;
    width: 38px;
    height: 15px;
    background: #9B7556;
    border-radius: 12px;
}

.robot-foot.left { left: 69px; }
.robot-foot.right { right: 69px; }

.hero-card {
    background: linear-gradient(120deg, #FAF7F2, #F1E6D9);
    border: 1px solid #E8D9C8;
    border-radius: 25px;
    padding: 35px;
}

.eyebrow {
    color: #9B7556;
    font-weight: 800;
    font-size: 12px;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.feature-card {
    background: #FAF7F2;
    border: 1px solid #EFE5D8;
    padding: 22px;
    border-radius: 18px;
    min-height: 150px;
}

.section-kicker {
    color: #9B7556;
    letter-spacing: 2px;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
}

.small-note {
    color: #927D6C;
    font-size: 13px;
}

footer {
    text-align: center;
    color: #927D6C;
    padding: 30px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL FILES
# --------------------------------------------------

@st.cache_resource
def load_assets():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, tfidf = load_assets()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# --------------------------------------------------
# TEXT PREPROCESSING
# IMPORTANT: Match this to your Colab training code.
# --------------------------------------------------

tokenizer = TweetTokenizer(preserve_case=False)
stemmer = PorterStemmer()

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    stop_words = set()

# Preserve negation words because they change sentiment.
stop_words = stop_words - {"not", "no", "nor"}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    tokens = tokenizer.tokenize(text)

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(tokens)

# --------------------------------------------------
# SENTIMENT PREDICTION
# --------------------------------------------------

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

SENTIMENT_COLORS = {
    "Positive": GREEN,
    "Neutral": TAN,
    "Negative": RED
}

def get_label(class_value):
    try:
        return LABELS[int(class_value)]
    except (ValueError, TypeError):
        return str(class_value)

def analyze_text(text):
    cleaned = clean_text(text)

    if not cleaned.strip():
        raise ValueError("Please enter a comment with some meaningful words.")

    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    sentiment = get_label(prediction)

    probabilities = None
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(vector)[0]
        probabilities = {
            get_label(cls): float(prob)
            for cls, prob in zip(model.classes_, raw_probs)
        }

    return {
        "original": text,
        "cleaned": cleaned,
        "sentiment": sentiment,
        "probabilities": probabilities
    }

def show_result(result):
    sentiment = result["sentiment"]
    color = SENTIMENT_COLORS.get(sentiment, BROWN)

    st.markdown(
        f"""
        <div style="
            background:#FAF7F2;
            border:1px solid #EFE5D8;
            border-left:6px solid {color};
            border-radius:16px;
            padding:22px;
            margin:12px 0;
        ">
            <div style="color:#927D6C;font-size:12px;font-weight:800;letter-spacing:2px;">
                DETECTED SENTIMENT
            </div>
            <div style="font-family:'Playfair Display',serif;font-size:32px;color:{color};font-weight:700;">
                {html.escape(sentiment)}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if result["probabilities"]:
        st.write("**Model probability scores**")
        for label, probability in result["probabilities"].items():
            st.progress(probability, text=f"{label}: {probability * 100:.1f}%")

    with st.expander("View processed text"):
        st.write(result["cleaned"])

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center;
border-bottom:1px solid #EFE5D8;padding:8px 0 18px 0;">
    <div style="font-family:'Playfair Display',serif;font-size:27px;
    color:#75513B;font-weight:800;">SENTI-X<span style="color:#C4A484;">.</span></div>
    <div style="color:#927D6C;font-size:13px;font-weight:600;">
        SOCIAL INTELLIGENCE ENGINE
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;gap:22px;flex-wrap:wrap;padding:15px 0 25px 0;
font-size:13px;font-weight:700;">
    <a href="#home">HOME</a>
    <a href="#analyzer">ANALYZER</a>
    <a href="#compare">COMPARE</a>
    <a href="#bulk">BULK LAB</a>
    <a href="#insights">INSIGHTS</a>
    <a href="#about">ABOUT</a>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

if not model_loaded:
    st.error(
        "The model files could not be loaded. Make sure sentiment_model.pkl "
        "and tfidf_vectorizer.pkl are in the same folder as app.py."
    )
    st.code(model_error)

# --------------------------------------------------
# HOME / HERO
# --------------------------------------------------

st.markdown('<div id="home"></div>', unsafe_allow_html=True)

left, right = st.columns([1.35, 0.85], vertical_alignment="center")

with left:
    st.markdown("""
    <div class="hero-card">
        <div class="eyebrow">YOUR AI SENTIMENT COMPANION</div>
        <h1 style="font-size:48px;line-height:1.12;margin-top:15px;">
            Understand the<br>feelings behind words.
        </h1>
        <p style="font-size:16px;line-height:1.8;">
            Meet SENTI-X, your friendly AI assistant for discovering
            the emotions hidden in social media comments.
            Turn everyday text into meaningful insights.
        </p>
        <div style="margin-top:22px;">
            <a href="#analyzer" style="
                display:inline-block;background:#75513B;color:white !important;
                padding:13px 23px;border-radius:12px;font-weight:700;">
                Start Analyzing &nbsp; →
            </a>
        </div>
        <p class="small-note" style="margin-top:20px;">
            Positive · Neutral · Negative
        </p>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="robot-wrap">
      <div class="robot">
        <div class="robot-antenna"></div>
        <div class="robot-ear left"></div>
        <div class="robot-ear right"></div>
        <div class="robot-head">
          <div class="robot-eye left"></div>
          <div class="robot-eye right"></div>
          <div class="robot-cheek left"></div>
          <div class="robot-cheek right"></div>
          <div class="robot-smile"></div>
        </div>
        <div class="robot-arm left"></div>
        <div class="robot-arm right"></div>
        <div class="robot-body"><div class="robot-heart">♥</div></div>
        <div class="robot-foot left"></div>
        <div class="robot-foot right"></div>
      </div>
    </div>
    <div style="text-align:center;color:#927D6C;font-weight:700;">
        Hi there! I'm SENTI-X 🤎
    </div>
    """, unsafe_allow_html=True)

st.write("")

metric1, metric2, metric3 = st.columns(3)
with metric1:
    st.metric("Sentiment Classes", "03", "Positive · Neutral · Negative")
with metric2:
    st.metric("TF-IDF Features", "10,000", "Text representation")
with metric3:
    st.metric("ML Algorithm", "Logistic Regression", "Classification model")

st.write("")
st.markdown("---")

# --------------------------------------------------
# FEATURES
# --------------------------------------------------

st.markdown('<div class="section-kicker">WHAT SENTI-X CAN DO</div>', unsafe_allow_html=True)
st.markdown("## Your words. Our intelligence.")

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown("""
    <div class="feature-card">
        <div style="font-size:27px;">♡</div>
        <h3>Sentiment Detection</h3>
        <p>Discover whether a comment expresses positive, neutral, or negative feelings.</p>
    </div>
    """, unsafe_allow_html=True)

with f2:
    st.markdown("""
    <div class="feature-card">
        <div style="font-size:27px;">⇄</div>
        <h3>Comment Comparison</h3>
        <p>Compare two comments and see how their detected sentiments differ.</p>
    </div>
    """, unsafe_allow_html=True)

with f3:
    st.markdown("""
    <div class="feature-card">
        <div style="font-size:27px;">▥</div>
        <h3>Bulk Analysis</h3>
        <p>Analyze a whole CSV file of comments and download the results.</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.markdown("---")

# --------------------------------------------------
# SENTIMENT ANALYZER
# --------------------------------------------------

st.markdown('<div id="analyzer"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">01 / TEXT INTELLIGENCE</div>', unsafe_allow_html=True)
st.markdown("## Sentiment Analyzer")
st.write("Enter a comment below and let SENTI-X understand its tone.")

comment = st.text_area(
    "Your comment",
    placeholder="Example: This product is amazing! I absolutely love it.",
    height=130,
    key="single_comment"
)

if st.button("Analyze Sentiment", key="analyze_button", use_container_width=True):
    if not model_loaded:
        st.error("The model is not loaded. Please check your model files.")
    elif not comment.strip():
        st.warning("Please enter a comment first.")
    else:
        try:
            result = analyze_text(comment)
            show_result(result)
        except Exception as e:
            st.error(f"Analysis failed: {e}")

st.write("")
st.markdown("---")

# --------------------------------------------------
# COMPARE COMMENTS
# --------------------------------------------------

st.markdown('<div id="compare"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">02 / SIDE-BY-SIDE ANALYSIS</div>', unsafe_allow_html=True)
st.markdown("## Compare two comments")
st.write("See how two different messages compare.")

c1, c2 = st.columns(2)

with c1:
    text_a = st.text_area(
        "Comment A",
        placeholder="I really love this service!",
        height=120,
        key="compare_a"
    )

with c2:
    text_b = st.text_area(
        "Comment B",
        placeholder="The service was disappointing.",
        height=120,
        key="compare_b"
    )

if st.button("Compare Comments", key="compare_button", use_container_width=True):
    if not model_loaded:
        st.error("The model is not loaded.")
    elif not text_a.strip() or not text_b.strip():
        st.warning("Please enter both comments.")
    else:
        try:
            ra = analyze_text(text_a)
            rb = analyze_text(text_b)

            ca, cb = st.columns(2)
            with ca:
                st.markdown("### Comment A")
                show_result(ra)
            with cb:
                st.markdown("### Comment B")
                show_result(rb)

            if ra["sentiment"] == rb["sentiment"]:
                st.info("Both comments have the same predicted sentiment.")
            else:
                st.success(
                    f"Different sentiments detected: {ra['sentiment']} and {rb['sentiment']}."
                )
        except Exception as e:
            st.error(f"Comparison failed: {e}")

st.write("")
st.markdown("---")

# --------------------------------------------------
# BULK FILE ANALYSIS - MULTIPLE FORMATS
# --------------------------------------------------

st.markdown('<div id="bulk"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">03 / FILE INTELLIGENCE</div>', unsafe_allow_html=True)
st.markdown("## Upload & Analyze Any File")
st.write("Upload a document and SENTI-X will extract and analyze its text.")

uploaded_file = st.file_uploader(
    "Choose your file",
    type=["csv", "xlsx", "txt", "pdf", "docx"],
    help="Supported formats: CSV, Excel, TXT, PDF and Word."
)

def extract_file_text(file):
    name = file.name.lower()

    if name.endswith(".csv"):
        df = pd.read_csv(file)
        text_column = st.selectbox(
            "Select the comment/text column",
            df.columns.tolist()
        )
        return df[text_column].fillna("").astype(str).tolist()

    elif name.endswith(".xlsx"):
        df = pd.read_excel(file)
        text_column = st.selectbox(
            "Select the comment/text column",
            df.columns.tolist()
        )
        return df[text_column].fillna("").astype(str).tolist()

    elif name.endswith(".txt"):
        content = file.getvalue().decode("utf-8", errors="ignore")
        return [line.strip() for line in content.splitlines() if line.strip()]

    elif name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(file)
        content = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
        return [line.strip() for line in content.splitlines() if line.strip()]

    elif name.endswith(".docx"):
        from docx import Document
        document = Document(file)
        return [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

    return []

if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")

    if st.button("Analyze Uploaded File", use_container_width=True):
        if not model_loaded:
            st.error("Model files are not loaded.")
        else:
            try:
                comments = extract_file_text(uploaded_file)

                if not comments:
                    st.warning(
                        "No readable text found. If this is a scanned PDF, "
                        "it may require OCR."
                    )
                else:
                    cleaned_comments = [clean_text(c) for c in comments]

                    valid = [
                        (original, cleaned)
                        for original, cleaned in zip(comments, cleaned_comments)
                        if cleaned.strip()
                    ]

                    if not valid:
                        st.warning("No meaningful text found in this file.")
                    else:
                        originals = [item[0] for item in valid]
                        cleaned = [item[1] for item in valid]

                        matrix = tfidf.transform(cleaned)
                        predictions = model.predict(matrix)

                        results = pd.DataFrame({
                            "Original Text": originals,
                            "Predicted Sentiment": [
                                get_label(p) for p in predictions
                            ]
                        })

                        if hasattr(model, "predict_proba"):
                            results["Top Class Probability"] = (
                                model.predict_proba(matrix).max(axis=1).round(4)
                            )

                        st.success(
                            f"Successfully analyzed {len(results)} text entries!"
                        )

                        st.markdown("### Analysis Results")
                        st.dataframe(results, use_container_width=True)

                        counts = results["Predicted Sentiment"].value_counts()

                        a, b, c = st.columns(3)

                        with a:
                            st.metric(
                                "Positive",
                                int(counts.get("Positive", 0))
                            )

                        with b:
                            st.metric(
                                "Neutral",
                                int(counts.get("Neutral", 0))
                            )

                        with c:
                            st.metric(
                                "Negative",
                                int(counts.get("Negative", 0))
                            )

                        fig = px.pie(
                            names=counts.index,
                            values=counts.values,
                            hole=0.55,
                            color=counts.index,
                            color_discrete_map={
                                "Positive": GREEN,
                                "Neutral": TAN,
                                "Negative": RED
                            },
                            title="Sentiment Distribution"
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        st.download_button(
                            "Download Analysis Results",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="sentix_results.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

            except Exception as e:
                st.error(f"Could not analyze this file: {e}")


# --------------------------------------------------
# INSIGHTS
# --------------------------------------------------

st.markdown('<div id="insights"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">04 / DATASET OVERVIEW</div>', unsafe_allow_html=True)
st.markdown("## Explore the training dataset")
st.write("The following figures represent the training dataset label counts.")

dataset_counts = pd.DataFrame({
    "Sentiment": ["Negative", "Neutral", "Positive"],
    "Comments": [7093, 20673, 17849]
})

chart1, chart2 = st.columns(2)

with chart1:
    fig = px.bar(
        dataset_counts,
        x="Sentiment",
        y="Comments",
        color="Sentiment",
        color_discrete_map={
            "Negative": RED,
            "Neutral": TAN,
            "Positive": GREEN
        },
        title="Number of examples per sentiment"
    )
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_color=DARK
    )
    st.plotly_chart(fig, use_container_width=True)

with chart2:
    fig = px.pie(
        dataset_counts,
        names="Sentiment",
        values="Comments",
        hole=0.55,
        color="Sentiment",
        color_discrete_map={
            "Negative": RED,
            "Neutral": TAN,
            "Positive": GREEN
        },
        title="Training dataset distribution"
    )
    fig.update_layout(
        paper_bgcolor="white",
        font_color=DARK
    )
    st.plotly_chart(fig, use_container_width=True)

st.info(
    "Dataset label counts: 7,093 Negative, 20,673 Neutral, and 17,849 Positive examples. "
    "These figures describe the training data, not the accuracy of the model."
)

st.write("")
st.markdown("---")

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

st.markdown('<div id="about"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">05 / THE PROJECT</div>', unsafe_allow_html=True)
st.markdown("## About SENTI-X")

st.markdown("""
<div class="hero-card">
    <h3 style="font-family:'Playfair Display',serif;">Making sense of social conversations.</h3>
    <p style="line-height:1.9;">
        SENTI-X is a machine-learning-based sentiment analysis project
        designed to classify social media comments into three categories:
        Positive, Neutral, and Negative.
    </p>
    <p style="line-height:1.9;">
        It uses TF-IDF to convert text into numerical features and a
        Logistic Regression classifier to predict sentiment.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

t1, t2, t3 = st.columns(3)

with t1:
    st.markdown("""
    <div class="feature-card">
        <h3>Python</h3>
        <p>Programming language used to build the application.</p>
    </div>
    """, unsafe_allow_html=True)

with t2:
    st.markdown("""
    <div class="feature-card">
        <h3>TF-IDF</h3>
        <p>Text feature extraction technique.</p>
    </div>
    """, unsafe_allow_html=True)

with t3:
    st.markdown("""
    <div class="feature-card">
        <h3>Logistic Regression</h3>
        <p>Machine learning classification algorithm.</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.markdown("---")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div style="text-align:center;padding:25px 0;">
    <div style="font-family:'Playfair Display',serif;font-size:26px;
    font-weight:800;color:#75513B;">SENTI-X.</div>
    <p style="color:#927D6C;">A little intelligence. A lot of understanding. 🤎</p>
    <p style="color:#B19B86;font-size:12px;">
        SOCIAL INTELLIGENCE ENGINE · MACHINE LEARNING PROJECT
    </p>
</div>
""", unsafe_allow_html=True)

/* WHITE TEXT ON DARK BROWN ELEMENTS */

.stButton button,
.stDownloadButton button {
    color: #FFFFFF !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    color: #FFFFFF !important;
}

/* Keep text readable on the light background */
.stApp,
.stApp p,
.stApp label,
.stApp li {
    color: #75513B;
}

/* White text on brown navigation links */
a[href="#analyzer"],
a[href="#home"],
a[href="#compare"],
a[href="#bulk"],
a[href="#insights"],
a[href="#about"] {
    color: #75513B !important;
}
