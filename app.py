import re
import html
from collections import Counter

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="SENTI-X 2.0 | Social Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# PREMIUM SENTI-X 2.0 DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --purple: #7357E8;
    --purple-dark: #5B43C7;
    --blue: #5685F5;
    --ink: #20213A;
    --muted: #85869B;
    --line: #ECECF4;
    --surface: #FFFFFF;
    --background: #F7F7FC;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #ECECF4;
}

section[data-testid="stSidebar"] > div {
    padding: 1.6rem 1.15rem;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 8px;
}

.brand-icon {
    width: 43px;
    height: 43px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 23px;
    font-weight: 800;
    background: linear-gradient(135deg, #8065F1, #4E7DEB);
    box-shadow: 0 7px 18px rgba(112, 87, 232, .25);
}

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #252440;
}

.brand-caption {
    color: #9696A9;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-left: 55px;
    margin-bottom: 34px;
}

.sidebar-label {
    color: #A1A1B2;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.6px;
    margin: 25px 0 10px 8px;
}

/* RADIO NAVIGATION */

section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 6px;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 11px;
    padding: 10px 12px;
    transition: all .2s ease;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #F3F1FF;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 13px;
    font-weight: 600;
    color: #66667C;
}

/* HEADINGS */

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: #252440 !important;
    letter-spacing: -0.7px;
}

h1 {
    font-weight: 800 !important;
}

h2, h3 {
    font-weight: 750 !important;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px 42px;
    border-radius: 24px;
    background: linear-gradient(115deg, #FFFFFF 0%, #F0EDFF 58%, #EAF1FF 100%);
    border: 1px solid #EAE7FA;
    margin-bottom: 28px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    border-radius: 50%;
    right: -75px;
    top: -105px;
    background: rgba(123, 99, 238, .09);
}

.hero-kicker {
    color: #7357E8;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    color: #252440;
    font-size: 37px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1.5px;
    max-width: 700px;
}

.hero-description {
    color: #77778F;
    font-size: 14px;
    line-height: 1.8;
    max-width: 650px;
    margin-top: 12px;
}

.hero-pill {
    display: inline-block;
    background: white;
    color: #6650D4;
    border: 1px solid #E2DDFB;
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 11px;
    font-weight: 700;
    margin-top: 19px;
}

/* CARDS */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #ECECF4;
    border-radius: 18px;
    padding: 21px 22px;
    min-height: 137px;
    box-shadow: 0 5px 20px rgba(40, 38, 80, .025);
}

.metric-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: #85859B;
    font-size: 12px;
    font-weight: 600;
}

.metric-icon {
    width: 34px;
    height: 34px;
    border-radius: 11px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #F0EDFF;
    color: #7357E8;
    font-size: 17px;
}

.metric-value {
    font-family: 'Manrope', sans-serif;
    color: #252440;
    font-size: 29px;
    font-weight: 800;
    margin-top: 14px;
    letter-spacing: -1px;
}

.metric-note {
    color: #A0A0B0;
    font-size: 11px;
    margin-top: 3px;
}

.panel {
    background: white;
    border: 1px solid #ECECF4;
    border-radius: 18px;
    padding: 23px;
    box-shadow: 0 5px 20px rgba(40, 38, 80, .025);
    margin-bottom: 18px;
}

.panel-title {
    font-family: 'Manrope', sans-serif;
    color: #292842;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: #9292A5;
    font-size: 12px;
    margin-bottom: 17px;
}

.section-eyebrow {
    color: #8068E5;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.7px;
    margin-bottom: 7px;
}

.muted {
    color: #85859B;
    font-size: 13px;
    line-height: 1.7;
}

/* BUTTONS AND INPUTS */

.stButton > button {
    background: linear-gradient(110deg, #795CEB, #5C7DEB);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 10px 20px;
    font-weight: 700;
    min-height: 43px;
    box-shadow: 0 5px 13px rgba(105, 91, 222, .17);
    transition: all .2s ease;
}

.stButton > button:hover {
    color: white;
    border: none;
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(105, 91, 222, .24);
}

.stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] {
    border-radius: 11px !important;
    border-color: #E6E5F0 !important;
    background: #FFFFFF !important;
}

.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #8A75ED !important;
    box-shadow: 0 0 0 1px #8A75ED !important;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* RESULT */

.result-card {
    border-radius: 17px;
    padding: 23px;
    background: linear-gradient(120deg, #F5F2FF, #F0F5FF);
    border: 1px solid #E6E1FC;
    margin: 12px 0 18px 0;
}

.result-label {
    font-size: 11px;
    color: #77748F;
    font-weight: 800;
    letter-spacing: 1.4px;
}

.result-value {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: #5E4AC8;
    margin-top: 5px;
}

.result-confidence {
    color: #77748F;
    font-size: 13px;
    margin-top: 5px;
}

/* FOOTER */

.footer {
    border-top: 1px solid #EAEAF2;
    padding-top: 18px;
    margin-top: 40px;
    color: #A0A0B0;
    font-size: 11px;
    text-align: center;
}

/* PLOTLY */

[data-testid="stPlotlyChart"] {
    border-radius: 14px;
    overflow: hidden;
}

/* HIDE STREAMLIT BRANDING */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# MODEL AND TEXT PREPROCESSING
# ---------------------------------------------------------

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

COLORS = {
    "Positive": "#27B58A",
    "Neutral": "#8A83A8",
    "Negative": "#EF6B79"
}


@st.cache_resource
def load_assets():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    stop_words = set(stopwords.words("english"))
    stop_words -= {"not", "no", "nor"}

    stemmer = PorterStemmer()

    return model, vectorizer, stop_words, stemmer


try:
    model, vectorizer, stop_words, stemmer = load_assets()
except Exception as error:
    st.error("The model files could not be loaded.")
    st.info(
        "Make sure sentiment_model.pkl and tfidf_vectorizer.pkl "
        "are uploaded to the same GitHub folder as app.py."
    )
    st.exception(error)
    st.stop()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)

    tokens = re.findall(r"[a-zA-Z']+", text)

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


def analyze(text):
    processed_text = clean_text(text)
    vector = vectorizer.transform([processed_text])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    sentiment = LABELS.get(int(prediction), str(prediction))
    confidence = float(np.max(probabilities)) * 100

    return sentiment, confidence, probabilities, vector


def chart_layout(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#77778F",
            size=12
        ),
        margin=dict(l=15, r=15, t=20, b=15),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    return fig


def metric_card(title, value, note, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-top">
            <span>{title}</span>
            <span class="metric-icon">{icon}</span>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def page_heading(eyebrow, title, description):
    st.markdown(f"""
    <div style="margin-bottom:25px;">
        <div class="section-eyebrow">{eyebrow}</div>
        <h1 style="font-size:30px; margin:0;">{title}</h1>
        <div class="muted" style="margin-top:7px;">{description}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">✦</div>
        <div class="brand-name">SENTI-X</div>
    </div>
    <div class="brand-caption">SOCIAL INTELLIGENCE</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">WORKSPACE</div>',
                unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "⌂  Command Center",
            "✦  AI Analysis Studio",
            "⚔  Sentiment Battle",
            "▦  Dataset Intelligence",
            "◉  Intelligence Observatory",
            "⌘  Explainable AI Lab",
            "ⓘ  About SENTI-X"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div class="sidebar-label">MODEL STATUS</div>
    <div style="
        background:#F3F1FF;
        border:1px solid #E8E3FF;
        border-radius:13px;
        padding:14px;
    ">
        <div style="color:#5E4AC8;font-weight:800;font-size:12px;">
            ● MODEL LOADED
        </div>
        <div style="font-size:11px;color:#85859B;margin-top:6px;">
            Logistic Regression<br>
            TF-IDF · 10,000 features
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:35px;color:#A0A0B0;font-size:10px;line-height:1.7;">
        SENTI-X 2.0<br>
        Social Media Sentiment Analysis<br>
        Built with Python and Streamlit
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# COMMAND CENTER
# ---------------------------------------------------------

if page == "⌂  Command Center":

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">✦ SOCIAL INTELLIGENCE PLATFORM</div>
        <div class="hero-title">
            Understand the emotions<br>behind every conversation.
        </div>
        <div class="hero-description">
            Turn social media comments into meaningful insights.
            SENTI-X uses machine learning to identify positive,
            negative and neutral opinions in text.
        </div>
        <div class="hero-pill">● AI ENGINE ONLINE &nbsp; · &nbsp; SENTIMENT ANALYSIS</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Your intelligence overview")
    st.markdown(
        '<p class="muted">A quick look at the machine learning engine powering SENTI-X.</p>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("AI MODEL", "LR", "Logistic Regression", "✦")

    with c2:
        metric_card("FEATURES", "10,000", "TF-IDF vocabulary", "▦")

    with c3:
        metric_card("CLASSES", "03", "Positive · Neutral · Negative", "◉")

    with c4:
        metric_card("ENGINE", "Ready", "Model successfully loaded", "✓")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Explore the platform</div>
            <div class="panel-subtitle">
                Your tools for understanding social conversations.
            </div>
        </div>
        """, unsafe_allow_html=True)

        features = [
            ("✦", "AI Analysis Studio",
             "Analyze a comment and discover its predicted sentiment."),
            ("⚔", "Sentiment Battle",
             "Compare two comments side by side."),
            ("▦", "Dataset Intelligence",
             "Explore the training dataset distribution."),
            ("◉", "Intelligence Observatory",
             "Analyze multiple comments from a CSV file."),
            ("⌘", "Explainable AI Lab",
             "Explore the words influencing a prediction.")
        ]

        for icon, title, description in features:
            st.markdown(f"""
            <div style="
                display:flex;
                gap:14px;
                align-items:center;
                background:white;
                border:1px solid #ECECF4;
                padding:15px;
                border-radius:14px;
                margin-bottom:10px;
            ">
                <div style="
                    width:40px;height:40px;
                    display:flex;align-items:center;justify-content:center;
                    background:#F0EDFF;border-radius:12px;
                    color:#7357E8;font-size:19px;
                ">{icon}</div>
                <div>
                    <div style="font-weight:800;color:#292842;font-size:13px;">
                        {title}
                    </div>
                    <div style="font-size:11px;color:#9292A5;margin-top:3px;">
                        {description}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">The three sentiment classes</div>
            <div class="panel-subtitle">
                The categories predicted by your trained model.
            </div>
        </div>
        """, unsafe_allow_html=True)

        class_data = pd.DataFrame({
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Meaning": [
                "Expresses satisfaction or happiness",
                "Expresses information without clear emotion",
                "Expresses dissatisfaction or criticism"
            ],
            "Color": ["#27B58A", "#8A83A8", "#EF6B79"]
        })

        for _, row in class_data.iterrows():
            st.markdown(f"""
            <div style="
                background:white;border:1px solid #ECECF4;
                border-radius:13px;padding:15px;margin-bottom:10px;
            ">
                <div style="display:flex;align-items:center;gap:9px;">
                    <div style="
                        width:10px;height:10px;border-radius:50%;
                        background:{row['Color']};
                    "></div>
                    <b style="font-size:13px;color:#292842;">
                        {row['Sentiment']}
                    </b>
                </div>
                <div style="font-size:11px;color:#9292A5;margin-top:7px;">
                    {row['Meaning']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Ready to discover the sentiment?</div>
        <div class="panel-subtitle">
            Open AI Analysis Studio from the sidebar to analyze your first comment.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# AI ANALYSIS STUDIO
# ---------------------------------------------------------

elif page == "✦  AI Analysis Studio":

    page_heading(
        "AI POWERED TEXT ANALYSIS",
        "AI Analysis Studio",
        "Enter a social media comment and let the model identify its sentiment."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.markdown('<div class="panel-title">Your text input</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-subtitle">Paste a comment, review or social media message below.</div>',
        unsafe_allow_html=True
    )

    user_text = st.text_area(
        "Comment",
        placeholder="Example: I absolutely love this product. The quality is amazing!",
        height=150,
        label_visibility="collapsed"
    )

    analyze_button = st.button("✦  Analyze sentiment", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    if analyze_button:

        if not user_text.strip():
            st.warning("Please enter a comment before analyzing.")

        else:
            sentiment, confidence, probabilities, vector = analyze(user_text)

            st.markdown("### Analysis result")

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">PREDICTED SENTIMENT</div>
                <div class="result-value">{sentiment.upper()}</div>
                <div class="result-confidence">
                    Model's highest class probability: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns([1, 1], gap="large")

            with col1:
                st.markdown("""
                <div class="panel">
                    <div class="panel-title">Class probabilities</div>
                    <div class="panel-subtitle">
                        Model probability scores for each sentiment class.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                probability_df = pd.DataFrame({
                    "Sentiment": [
                        LABELS[int(c)] for c in model.classes_
                    ],
                    "Probability": probabilities
                })

                fig = px.bar(
                    probability_df,
                    x="Sentiment",
                    y="Probability",
                    color="Sentiment",
                    color_discrete_map=COLORS,
                    text=probability_df["Probability"].apply(
                        lambda x: f"{x*100:.1f}%"
                    )
                )

                fig.update_traces(textposition="outside")
                fig.update_yaxes(
                    tickformat=".0%",
                    range=[0, 1.15],
                    title=""
                )
                fig.update_xaxes(title="")
                fig = chart_layout(fig, 300)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("""
                <div class="panel">
                    <div class="panel-title">Your submitted comment</div>
                    <div class="panel-subtitle">
                        Original text provided for analysis.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.info(user_text)

                st.markdown("**Processed text**")
                st.code(clean_text(user_text) or "(No words remaining after preprocessing)")

                st.caption(
                    "The displayed percentage is the model's predicted "
                    "class probability, not a guarantee of correctness."
                )


# ---------------------------------------------------------
# SENTIMENT BATTLE
# ---------------------------------------------------------

elif page == "⚔  Sentiment Battle":

    page_heading(
        "SIDE-BY-SIDE COMPARISON",
        "Sentiment Battle Arena",
        "Compare two comments and see how your model interprets their emotions."
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Comment A</div>
            <div class="panel-subtitle">First message</div>
        </div>
        """, unsafe_allow_html=True)

        text_a = st.text_area(
            "First comment",
            placeholder="I love this product. It is fantastic!",
            height=130,
            key="battle_a"
        )

    with col2:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Comment B</div>
            <div class="panel-subtitle">Second message</div>
        </div>
        """, unsafe_allow_html=True)

        text_b = st.text_area(
            "Second comment",
            placeholder="This was a terrible experience.",
            height=130,
            key="battle_b"
        )

    if st.button("⚔  Compare both comments", use_container_width=True):

        if not text_a.strip() or not text_b.strip():
            st.warning("Please enter both comments to compare.")

        else:
            result_a = analyze(text_a)
            result_b = analyze(text_b)

            a, b = st.columns(2, gap="large")

            for column, title, result in [
                (a, "COMMENT A", result_a),
                (b, "COMMENT B", result_b)
            ]:
                with column:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">{title}</div>
                        <div class="result-value">{result[0].upper()}</div>
                        <div class="result-confidence">
                            Highest class probability: {result[1]:.2f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            comparison_df = pd.DataFrame({
                "Comment": ["Comment A", "Comment B"],
                "Probability": [result_a[1], result_b[1]],
                "Sentiment": [result_a[0], result_b[0]]
            })

            fig = px.bar(
                comparison_df,
                x="Comment",
                y="Probability",
                color="Sentiment",
                color_discrete_map=COLORS,
                text=comparison_df["Probability"].apply(
                    lambda x: f"{x:.1f}%"
                )
            )

            fig.update_traces(textposition="outside")
            fig.update_yaxes(title="Highest class probability (%)")
            fig.update_xaxes(title="")
            fig = chart_layout(fig, 330)

            st.markdown("### Comparison overview")
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------
# DATASET INTELLIGENCE
# ---------------------------------------------------------

elif page == "▦  Dataset Intelligence":

    page_heading(
        "TRAINING DATA INSIGHTS",
        "Dataset Intelligence",
        "Explore the label distribution of the TweetEval training dataset."
    )

    # These are the training label counts shared from your Colab output.
    dataset = pd.DataFrame({
        "Label": [0, 1, 2],
        "Sentiment": ["Negative", "Neutral", "Positive"],
        "Comments": [7093, 20673, 17849]
    })

    total = int(dataset["Comments"].sum())

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("TOTAL TRAINING ROWS", f"{total:,}", "TweetEval training split", "▦")

    with c2:
        metric_card("LARGEST CLASS", "Neutral", "20,673 examples", "◉")

    with c3:
        metric_card("SENTIMENT CLASSES", "03", "Negative · Neutral · Positive", "✦")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Training label distribution</div>
            <div class="panel-subtitle">
                Number of examples in each sentiment category.
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig = px.bar(
            dataset,
            x="Sentiment",
            y="Comments",
            color="Sentiment",
            color_discrete_map=COLORS,
            text="Comments"
        )

        fig.update_traces(textposition="outside")
        fig.update_xaxes(title="")
        fig.update_yaxes(title="Number of comments")
        fig = chart_layout(fig, 330)

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Dataset composition</div>
            <div class="panel-subtitle">
                Share of the training examples by sentiment.
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig = px.pie(
            dataset,
            names="Sentiment",
            values="Comments",
            color="Sentiment",
            color_discrete_map=COLORS,
            hole=0.62
        )

        fig.update_traces(
            textposition="outside",
            textinfo="label+percent"
        )
        fig = chart_layout(fig, 330)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Dataset details")
    display_df = dataset.copy()
    display_df["Percentage"] = (
        display_df["Comments"] / total * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Label mapping used: 0 = Negative, 1 = Neutral, 2 = Positive. "
        "Counts are from the training-label output shared from your Colab notebook."
    )


# ---------------------------------------------------------
# INTELLIGENCE OBSERVATORY - CSV ANALYSIS
# ---------------------------------------------------------

elif page == "◉  Intelligence Observatory":

    page_heading(
        "BULK SENTIMENT PROCESSING",
        "Intelligence Observatory",
        "Upload a CSV file and analyze multiple social media comments in one run."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Upload your dataset</div>
        <div class="panel-subtitle">
            Your CSV file must contain a column with text comments.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.warning("Your CSV file is empty.")

            else:
                st.success(f"Uploaded successfully: {len(df):,} rows found.")

                selected_column = st.selectbox(
                    "Select the column containing comments",
                    df.columns
                )

                if st.button("✦  Analyze CSV", use_container_width=True):

                    results = []

                    progress = st.progress(0)
                    status = st.empty()

                    total_rows = len(df)

                    for index, value in enumerate(df[selected_column]):

                        if pd.isna(value) or not str(value).strip():
                            results.append({
                                "Comment": value,
                                "Sentiment": "Empty",
                                "Probability (%)": None
                            })

                        else:
                            sentiment, confidence, _, _ = analyze(value)

                            results.append({
                                "Comment": value,
                                "Sentiment": sentiment,
                                "Probability (%)": round(confidence, 2)
                            })

                        progress.progress((index + 1) / total_rows)

                    status.success("Analysis completed!")

                    results_df = pd.DataFrame(results)

                    st.session_state["csv_results"] = results_df

        except Exception as error:
            st.error("Unable to read this CSV file.")
            st.exception(error)

    if "csv_results" in st.session_state:

        results_df = st.session_state["csv_results"]

        st.markdown("### Analysis results")

        valid_results = results_df[
            results_df["Sentiment"].isin(
                ["Positive", "Neutral", "Negative"]
            )
        ]

        counts = valid_results["Sentiment"].value_counts()

        positive = int(counts.get("Positive", 0))
        neutral = int(counts.get("Neutral", 0))
        negative = int(counts.get("Negative", 0))

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("POSITIVE", f"{positive:,}", "Positive comments", "↗")

        with c2:
            metric_card("NEUTRAL", f"{neutral:,}", "Neutral comments", "◉")

        with c3:
            metric_card("NEGATIVE", f"{negative:,}", "Negative comments", "↘")

        st.markdown("<br>", unsafe_allow_html=True)

        if not valid_results.empty:
            chart_df = (
                valid_results["Sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Comments")
            )

            fig = px.pie(
                chart_df,
                names="Sentiment",
                values="Comments",
                hole=0.58,
                color="Sentiment",
                color_discrete_map=COLORS
            )

            fig.update_traces(textinfo="label+percent")
            fig = chart_layout(fig, 320)

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Processed comments")
        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇  Download analysis as CSV",
            data=csv_data,
            file_name="senti_x_analysis_results.csv",
            mime="text/csv",
            use_container_width=True
        )


# ---------------------------------------------------------
# EXPLAINABLE AI LAB
# ---------------------------------------------------------

elif page == "⌘  Explainable AI Lab":

    page_heading(
        "MODEL INTERPRETABILITY",
        "Explainable AI Lab",
        "Explore which words contributed to the model's selected sentiment."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Investigate a prediction</div>
        <div class="panel-subtitle">
            Enter a comment to inspect the strongest word contributions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    explain_text = st.text_area(
        "Text to explain",
        placeholder="I really love this amazing service!",
        height=120
    )

    if st.button("⌘  Explain prediction", use_container_width=True):

        if not explain_text.strip():
            st.warning("Please enter a comment first.")

        else:
            sentiment, confidence, probabilities, vector = analyze(explain_text)

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">MODEL PREDICTION</div>
                <div class="result-value">{sentiment.upper()}</div>
                <div class="result-confidence">
                    Highest class probability: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            if hasattr(model, "coef_") and hasattr(vectorizer, "get_feature_names_out"):

                class_index = list(model.classes_).index(
                    model.predict(vector)[0]
                )

                coefficients = model.coef_[class_index]
                feature_values = vector.toarray()[0]
                feature_names = vectorizer.get_feature_names_out()

                contributions = feature_values * coefficients

                top_indices = np.argsort(
                    np.abs(contributions)
                )[::-1][:12]

                explanation_data = []

                for i in top_indices:
                    if feature_values[i] != 0:
                        explanation_data.append({
                            "Word / Phrase": feature_names[i],
                            "Contribution": float(contributions[i]),
                            "Direction": (
                                "Supports selected class"
                                if contributions[i] >= 0
                                else "Opposes selected class"
                            )
                        })

                if explanation_data:
                    explanation_df = pd.DataFrame(explanation_data)

                    st.markdown("### Important words and phrases")

                    fig = px.bar(
                        explanation_df.sort_values("Contribution"),
                        x="Contribution",
                        y="Word / Phrase",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Supports selected class": "#27B58A",
                            "Opposes selected class": "#EF6B79"
                        }
                    )

                    fig.update_layout(
                        xaxis_title="Linear contribution",
                        yaxis_title="",
                        showlegend=True
                    )

                    fig = chart_layout(fig, 390)
                    st.plotly_chart(fig, use_container_width=True)

                    st.dataframe(
                        explanation_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info(
                        "No vocabulary features from the comment were found "
                        "by the vectorizer after preprocessing."
                    )

            else:
                st.info(
                    "Feature-level explanations are unavailable for this model."
                )

            st.caption(
                "These are linear feature contributions for the selected "
                "Logistic Regression class, not causal explanations."
            )


# ---------------------------------------------------------
# ABOUT SENTI-X
# ---------------------------------------------------------

elif page == "ⓘ  About SENTI-X":

    page_heading(
        "ABOUT THE PROJECT",
        "Meet SENTI-X 2.0",
        "A machine learning project designed to understand sentiment in social media text."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-kicker">THE SOCIAL INTELLIGENCE ENGINE</div>
        <div class="hero-title">Turning words into insights.</div>
        <div class="hero-description">
            SENTI-X is a sentiment analysis application that uses natural
            language processing and machine learning to classify text into
            positive, negative and neutral categories.
        </div>
        <div class="hero-pill">PYTHON · NLP · MACHINE LEARNING · STREAMLIT</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology stack")

    technologies = [
        ("Python", "Core programming language"),
        ("NLTK", "Text preprocessing and stemming"),
        ("TF-IDF", "Converts text into numerical features"),
        ("Logistic Regression", "Machine learning classification algorithm"),
        ("Scikit-learn", "Machine learning tools"),
        ("Streamlit", "Interactive web application"),
        ("Plotly", "Interactive data visualizations")
    ]

    for name, description in technologies:
        st.markdown(f"""
        <div style="
            background:white;border:1px solid #ECECF4;
            border-radius:13px;padding:14px 17px;
            margin-bottom:9px;display:flex;
            justify-content:space-between;gap:15px;
        ">
            <b style="color:#5E4AC8;font-size:13px;">{name}</b>
            <span style="color:#85859B;font-size:12px;text-align:right;">
                {description}
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### How the system works")

    steps = [
        ("01", "Text input", "A user submits a social media comment."),
        ("02", "Preprocessing", "Text is cleaned and transformed."),
        ("03", "TF-IDF", "Text is converted into numerical features."),
        ("04", "Classification", "Logistic Regression predicts a sentiment."),
        ("05", "Visualization", "The application displays the result.")
    ]

    for number, title, description in steps:
        st.markdown(f"""
        <div style="
            display:flex;align-items:center;gap:16px;
            background:white;border:1px solid #ECECF4;
            border-radius:13px;padding:15px;margin-bottom:9px;
        ">
            <div style="
                min-width:39px;height:39px;border-radius:12px;
                display:flex;align-items:center;justify-content:center;
                background:#F0EDFF;color:#7357E8;font-weight:800;
            ">{number}</div>
            <div>
                <div style="font-weight:800;color:#292842;font-size:13px;">
                    {title}
                </div>
                <div style="font-size:11px;color:#9292A5;margin-top:3px;">
                    {description}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown("""
<div class="footer">
    <b style="color:#6D57D8;">SENTI-X 2.0</b>
    &nbsp; · &nbsp; The Social Intelligence Engine
    <br>
    Built with Python, Machine Learning and Streamlit
</div>
""", unsafe_allow_html=True)
