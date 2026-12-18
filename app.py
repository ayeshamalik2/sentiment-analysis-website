
import re
import html
import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

from nltk.tokenize import TweetTokenizer
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# ==========================================
# 1. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="SENTI-X | Social Intelligence Engine",
    page_icon="🤎",
    layout="wide"
)

# ==========================================
# 2. COLOURS
# ==========================================

BG = "#FFFFFF"
CREAM = "#FAF7F2"
BEIGE = "#EFE5D8"
TAN = "#D5B99C"
BROWN = "#75513B"
DARK = "#38271F"
MUTED = "#927D6C"
GREEN = "#788B70"
RED = "#B66D5B"

# ==========================================
# 3. WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

.stApp {
    background: #FFFFFF;
    color: #38271F;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    color: #75513B !important;
    font-family: 'Playfair Display', serif !important;
}

p, label, li {
    color: #75513B;
}

.stTextArea textarea,
.stTextInput input {
    background: #FFFCF8 !important;
    color: #38271F !important;
    border: 1px solid #D5B99C !important;
    border-radius: 12px !important;
}

.stButton button,
.stDownloadButton button {
    background: #75513B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    padding: 10px 18px !important;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #38271F !important;
    color: #FFFFFF !important;
}

div[data-testid="stMetric"] {
    background: #FAF7F2;
    border: 1px solid #EFE5D8;
    padding: 18px;
    border-radius: 16px;
}

div[data-testid="stMetricValue"] {
    color: #75513B !important;
}

div[data-testid="stMetricLabel"] {
    color: #75513B !important;
}

section[data-testid="stSidebar"] {
    background: #FAF7F2;
}

hr {
    border-color: #EFE5D8;
}

.hero-card {
    background: linear-gradient(120deg, #FAF7F2, #EFE5D8);
    border: 1px solid #E8D9C8;
    border-radius: 25px;
    padding: 35px;
    color: #38271F;
}

.hero-card h1,
.hero-card h2,
.hero-card h3,
.hero-card p {
    color: #38271F !important;
}

.eyebrow {
    color: #9B7556;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.feature-card {
    background: #FAF7F2;
    border: 1px solid #EFE5D8;
    border-radius: 18px;
    padding: 22px;
    min-height: 165px;
}

.feature-card h3 {
    color: #75513B !important;
}

.feature-card p {
    color: #75513B !important;
}

.section-kicker {
    color: #9B7556;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.robot-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 20px;
}

.robot {
    width: 230px;
    height: 260px;
    position: relative;
    animation: float 3s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-12px); }
}

.antenna {
    width: 7px;
    height: 28px;
    background: #B89572;
    position: absolute;
    top: 0;
    left: 111px;
    border-radius: 10px;
}

.antenna:after {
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
    top: 25px;
    left: 23px;
    width: 184px;
    height: 142px;
    background: linear-gradient(145deg, #FFFDF9, #EADBC9);
    border: 5px solid #9B7556;
    border-radius: 48px;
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
    top: 180px;
    left: 60px;
    width: 110px;
    height: 67px;
    background: linear-gradient(145deg, #F5EBDD, #D7BFA6);
    border: 4px solid #9B7556;
    border-radius: 28px;
}

.robot-heart {
    position: absolute;
    top: 16px;
    left: 42px;
    font-size: 22px;
}

.robot-arm {
    position: absolute;
    top: 190px;
    width: 23px;
    height: 47px;
    background: #EADBC9;
    border: 4px solid #9B7556;
    border-radius: 15px;
}

.robot-arm.left {
    left: 36px;
    transform: rotate(20deg);
}

.robot-arm.right {
    right: 36px;
    transform: rotate(-20deg);
}

.robot-foot {
    position: absolute;
    top: 242px;
    width: 38px;
    height: 15px;
    background: #9B7556;
    border-radius: 12px;
}

.robot-foot.left { left: 69px; }
.robot-foot.right { right: 69px; }

.small-note {
    color: #927D6C !important;
    font-size: 13px;
}

/* WHITE TEXT ONLY ON DARK BROWN AREAS */

.stButton button,
.stDownloadButton button,
.dark-panel,
.dark-panel p,
.dark-panel h1,
.dark-panel h2,
.dark-panel h3 {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_assets():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, tfidf = load_assets()
    model_loaded = True
except Exception:
    model_loaded = False

# ==========================================
# 5. TEXT PREPROCESSING
# ==========================================

tokenizer = TweetTokenizer(preserve_case=False)
stemmer = PorterStemmer()

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    stop_words = set()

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

# ==========================================
# 6. SENTIMENT PREDICTION
# ==========================================

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

COLORS = {
    "Positive": GREEN,
    "Neutral": TAN,
    "Negative": RED
}

def get_label(value):
    try:
        return LABELS[int(value)]
    except (ValueError, TypeError):
        return str(value)

def analyze_text(text):
    cleaned = clean_text(text)

    if not cleaned.strip():
        raise ValueError("Please enter meaningful text.")

    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]

    result = {
        "sentiment": get_label(prediction),
        "cleaned": cleaned,
        "probabilities": None
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]

        result["probabilities"] = {
            get_label(cls): float(prob)
            for cls, prob in zip(model.classes_, probabilities)
        }

    return result

def show_result(result):
    sentiment = result["sentiment"]
    color = COLORS.get(sentiment, BROWN)

    st.markdown(
        f"""
        <div style="
            background:#FAF7F2;
            border-left:6px solid {color};
            border-radius:15px;
            padding:22px;
            margin:12px 0;
        ">
            <div style="color:#927D6C;font-size:12px;font-weight:800;">
                DETECTED SENTIMENT
            </div>
            <div style="font-size:32px;font-weight:800;color:{color};">
                {html.escape(sentiment)}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if result["probabilities"]:
        st.write("**Model probability scores**")

        for label, probability in result["probabilities"].items():
            st.progress(
                probability,
                text=f"{label}: {probability * 100:.1f}%"
            )

    with st.expander("View processed text"):
        st.write(result["cleaned"])

# ==========================================
# 7. TOP NAVIGATION
# ==========================================

st.markdown("""
<div style="
display:flex;
justify-content:space-between;
align-items:center;
border-bottom:1px solid #EFE5D8;
padding:10px 0 18px 0;
">
    <div style="
    font-family:'Playfair Display',serif;
    font-size:28px;
    color:#75513B;
    font-weight:800;">
        SENTI-X<span style="color:#C4A484;">.</span>
    </div>

    <div style="
    color:#927D6C;
    font-size:12px;
    font-weight:700;">
        SOCIAL INTELLIGENCE ENGINE
    </div>
</div>

<div style="
display:flex;
gap:20px;
flex-wrap:wrap;
padding:18px 0;
font-size:13px;
font-weight:700;">
    <a href="#home">HOME</a>
    <a href="#analyzer">ANALYZER</a>
    <a href="#compare">COMPARE</a>
    <a href="#bulk">BULK ANALYSIS</a>
    <a href="#insights">INSIGHTS</a>
    <a href="#about">ABOUT</a>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(
        "The model could not be loaded. Please check that both model files "
        "are present in your GitHub project folder."
    )

# ==========================================
# 8. HOME PAGE AND ROBOT
# ==========================================

st.markdown('<div id="home"></div>', unsafe_allow_html=True)

left, right = st.columns([1.3, 0.9], vertical_alignment="center")

with left:
    st.markdown("""
    <div class="hero-card">
        <div class="eyebrow">YOUR FRIENDLY AI COMPANION</div>

        <h1 style="font-size:47px;line-height:1.15;">
            Understand the feelings behind words.
        </h1>

        <p style="font-size:16px;line-height:1.8;">
            Meet SENTI-X, your friendly AI assistant.
            Discover the emotions hidden inside social media comments
            with the power of machine learning.
        </p>

        <a href="#analyzer" style="
            display:inline-block;
            background:#75513B;
            color:#FFFFFF !important;
            padding:13px 22px;
            border-radius:12px;
            font-weight:700;
            margin-top:12px;">
            Start Analyzing →
        </a>

        <p class="small-note">
            Positive · Neutral · Negative
        </p>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="robot-wrap">
        <div class="robot">
            <div class="antenna"></div>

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

            <div class="robot-body">
                <div class="robot-heart">♥</div>
            </div>

            <div class="robot-foot left"></div>
            <div class="robot-foot right"></div>
        </div>
    </div>

    <div style="
    text-align:center;
    color:#75513B;
    font-weight:700;">
        Hello! I'm SENTI-X 🤎
    </div>
    """, unsafe_allow_html=True)

st.write("")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Sentiment Classes", "03")

with m2:
    st.metric("TF-IDF Features", "10,000")

with m3:
    st.metric("ML Algorithm", "Logistic Regression")

st.markdown("---")

# ==========================================
# 9. FEATURES
# ==========================================

st.markdown(
    '<div class="section-kicker">WHAT SENTI-X CAN DO</div>',
    unsafe_allow_html=True
)

st.markdown("## Your words. Our intelligence.")

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown("""
    <div class="feature-card">
        <h3>♡ Sentiment Detection</h3>
        <p>Find out whether a comment is positive, neutral or negative.</p>
    </div>
    """, unsafe_allow_html=True)

with f2:
    st.markdown("""
    <div class="feature-card">
        <h3>⇄ Comment Comparison</h3>
        <p>Compare the feelings expressed in two different comments.</p>
    </div>
    """, unsafe_allow_html=True)

with f3:
    st.markdown("""
    <div class="feature-card">
        <h3>▥ Bulk Analysis</h3>
        <p>Upload a document and analyze multiple text entries.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# 10. SINGLE COMMENT ANALYZER
# ==========================================

st.markdown('<div id="analyzer"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">01 / TEXT INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.markdown("## Sentiment Analyzer")

st.write("Write a comment and let SENTI-X analyze its sentiment.")

comment = st.text_area(
    "Enter your comment",
    placeholder="Example: This product is amazing! I absolutely love it.",
    height=130,
    key="single_comment"
)

if st.button("Analyze Sentiment", use_container_width=True):

    if not model_loaded:
        st.error("The machine learning model is not available.")

    elif not comment.strip():
        st.warning("Please enter a comment first.")

    else:
        try:
            result = analyze_text(comment)
            show_result(result)

        except Exception:
            st.error("Something went wrong during analysis.")

st.markdown("---")

# ==========================================
# 11. COMPARE TWO COMMENTS
# ==========================================

st.markdown('<div id="compare"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">02 / SIDE-BY-SIDE ANALYSIS</div>',
    unsafe_allow_html=True
)

st.markdown("## Compare Two Comments")

col1, col2 = st.columns(2)

with col1:
    text_a = st.text_area(
        "Comment A",
        placeholder="I really love this service!",
        height=120
    )

with col2:
    text_b = st.text_area(
        "Comment B",
        placeholder="The service was disappointing.",
        height=120
    )

if st.button("Compare Comments", use_container_width=True):

    if not model_loaded:
        st.error("The model is not available.")

    elif not text_a.strip() or not text_b.strip():
        st.warning("Please enter both comments.")

    else:
        try:
            result_a = analyze_text(text_a)
            result_b = analyze_text(text_b)

            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("### Comment A")
                show_result(result_a)

            with col_b:
                st.markdown("### Comment B")
                show_result(result_b)

            if result_a["sentiment"] == result_b["sentiment"]:
                st.info("Both comments have the same predicted sentiment.")
            else:
                st.success(
                    "The comments have different predicted sentiments."
                )

        except Exception:
            st.error("Could not compare these comments.")

st.markdown("---")

# ==========================================
# 12. MULTIPLE FILE UPLOAD
# ==========================================

st.markdown('<div id="bulk"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">03 / FILE INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.markdown("## Upload & Analyze Your File")

st.write(
    "Upload CSV, Excel, TXT, PDF or Word documents to analyze their text."
)

uploaded_file = st.file_uploader(
    "Choose a file",
    type=["csv", "xlsx", "txt", "pdf", "docx"],
    help="Supported formats: CSV, Excel, TXT, PDF and Word."
)

def extract_file_text(file, selected_column=None):

    filename = file.name.lower()

    if filename.endswith(".csv"):
        df = pd.read_csv(file)
        if selected_column is None:
            selected_column = df.columns[0]
        return df[selected_column].fillna("").astype(str).tolist()

    elif filename.endswith(".xlsx"):
        df = pd.read_excel(file)
        if selected_column is None:
            selected_column = df.columns[0]
        return df[selected_column].fillna("").astype(str).tolist()

    elif filename.endswith(".txt"):
        content = file.getvalue().decode("utf-8", errors="ignore")
        return [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

    elif filename.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(file)

        content = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        return [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

    elif filename.endswith(".docx"):
        from docx import Document

        document = Document(file)

        return [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

    return []

if uploaded_file is not None:

    st.success("File uploaded: " + uploaded_file.name)

    selected_column = None

    if uploaded_file.name.lower().endswith((".csv", ".xlsx")):

        try:
            if uploaded_file.name.lower().endswith(".csv"):
                preview_df = pd.read_csv(uploaded_file)
            else:
                preview_df = pd.read_excel(uploaded_file)

            st.write("### File Preview")
            st.dataframe(preview_df.head(), use_container_width=True)

            selected_column = st.selectbox(
                "Select the column containing comments",
                preview_df.columns.tolist()
            )

        except Exception:
            st.error("Could not read this spreadsheet.")

    if st.button("Analyze Uploaded File", use_container_width=True):

        if not model_loaded:
            st.error("The model is not available.")

        else:
            try:
                comments = extract_file_text(
                    uploaded_file,
                    selected_column
                )

                cleaned = [clean_text(c) for c in comments]

                valid_data = [
                    (original, processed)
                    for original, processed in zip(comments, cleaned)
                    if processed.strip()
                ]

                if not valid_data:
                    st.warning("No readable text was found in this file.")

                else:
                    originals = [x[0] for x in valid_data]
                    processed = [x[1] for x in valid_data]

                    matrix = tfidf.transform(processed)
                    predictions = model.predict(matrix)

                    results = pd.DataFrame({
                        "Original Text": originals,
                        "Predicted Sentiment": [
                            get_label(p) for p in predictions
                        ]
                    })

                    if hasattr(model, "predict_proba"):
                        results["Top Class Probability"] = (
                            model.predict_proba(matrix)
                            .max(axis=1)
                            .round(4)
                        )

                    st.success(
                        f"Successfully analyzed {len(results)} text entries!"
                    )

                    st.markdown("### Analysis Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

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

                    fig.update_layout(
                        paper_bgcolor="white",
                        font_color=DARK
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Results",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="sentix_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            except Exception:
                st.error(
                    "The file could not be analyzed. Please check its format "
                    "and try again."
                )

st.markdown("---")

# ==========================================
# 13. DATASET INSIGHTS
# ==========================================

st.markdown('<div id="insights"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">04 / DATASET OVERVIEW</div>',
    unsafe_allow_html=True
)

st.markdown("## Explore the Training Dataset")

st.write("Distribution of sentiment labels in the training dataset.")

dataset = pd.DataFrame({
    "Sentiment": ["Negative", "Neutral", "Positive"],
    "Comments": [7093, 20673, 17849]
})

chart1, chart2 = st.columns(2)

with chart1:

    fig = px.bar(
        dataset,
        x="Sentiment",
        y="Comments",
        color="Sentiment",
        color_discrete_map={
            "Positive": GREEN,
            "Neutral": TAN,
            "Negative": RED
        },
        title="Training Examples by Sentiment"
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
        dataset,
        names="Sentiment",
        values="Comments",
        hole=0.55,
        color="Sentiment",
        color_discrete_map={
            "Positive": GREEN,
            "Neutral": TAN,
            "Negative": RED
        },
        title="Training Dataset Distribution"
    )

    fig.update_layout(
        paper_bgcolor="white",
        font_color=DARK
    )

    st.plotly_chart(fig, use_container_width=True)

st.info(
    "Training dataset: 7,093 Negative, 20,673 Neutral and "
    "17,849 Positive examples. These are dataset counts, not model accuracy."
)

st.markdown("---")

# ==========================================
# 14. ABOUT
# ==========================================

st.markdown('<div id="about"></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-kicker">05 / THE PROJECT</div>',
    unsafe_allow_html=True
)

st.markdown("## About SENTI-X")

st.markdown("""
<div class="hero-card">
    <h3>Making sense of social conversations.</h3>

    <p style="line-height:1.9;">
        SENTI-X is a machine-learning-based sentiment analysis
        application designed to classify social media comments
        into Positive, Neutral and Negative categories.
    </p>

    <p style="line-height:1.9;">
        The project uses TF-IDF for text feature extraction
        and Logistic Regression for sentiment classification.
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

t1, t2, t3 = st.columns(3)

with t1:
    st.markdown("""
    <div class="feature-card">
        <h3>Python</h3>
        <p>Used to build the application.</p>
    </div>
    """, unsafe_allow_html=True)

with t2:
    st.markdown("""
    <div class="feature-card">
        <h3>TF-IDF</h3>
        <p>Converts text into numerical features.</p>
    </div>
    """, unsafe_allow_html=True)

with t3:
    st.markdown("""
    <div class="feature-card">
        <h3>Logistic Regression</h3>
        <p>Predicts the sentiment category.</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:25px 0;">

    <div style="
    font-family:'Playfair Display',serif;
    font-size:28px;
    font-weight:800;
    color:#75513B;">
        SENTI-X.
    </div>

    <p style="color:#927D6C;">
        A little intelligence. A lot of understanding. 🤎
    </p>

    <p style="color:#B19B86;font-size:12px;">
        SOCIAL INTELLIGENCE ENGINE · MACHINE LEARNING PROJECT
    </p>

</div>
""", unsafe_allow_html=True)
