
import re
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ==========================================
# SENTI-X | SOCIAL INTELLIGENCE ENGINE
# ==========================================

st.set_page_config(
    page_title="SENTI-X | Social Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# COLOUR PALETTE
# ==========================================

COLORS = {
    "Positive": "#71866B",
    "Neutral": "#C4A484",
    "Negative": "#A65F4F"
}

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# ==========================================
# WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700;800&display=swap');

:root {
    --bg: #F5EFE5;
    --panel: #FFFCF7;
    --panel2: #EDE2D3;
    --ink: #493326;
    --muted: #8B7767;
    --line: rgba(105, 75, 52, .14);
    --brown: #8B6248;
    --tan: #C4A484;
    --beige: #E6D6C3;
}

html {
    scroll-behavior: smooth;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #E9DCCB, transparent 38%),
        linear-gradient(180deg, #F8F3EB, #F2E9DC);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.1rem;
    padding-bottom: 4rem;
}

#MainMenu, footer {
    visibility: hidden;
}

h1, h2, h3, h4 {
    font-family: 'Playfair Display', serif !important;
    color: var(--ink) !important;
}

[data-testid="stMarkdownContainer"] p {
    color: var(--muted);
}

hr {
    border-color: var(--line) !important;
}

/* NAVIGATION */

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 15px 20px;
    margin-bottom: 25px;
    background: rgba(255,252,247,.9);
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: 0 8px 25px rgba(82,55,35,.06);
}

.logo {
    display: flex;
    align-items: center;
    gap: 11px;
}

.logo-mark {
    width: 41px;
    height: 41px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    color: white;
    background: linear-gradient(135deg,#8B6248,#C4A484);
}

.logo-name {
    font-family: 'Playfair Display';
    font-size: 23px;
    font-weight: 800;
    color: #493326;
    letter-spacing: 1px;
}

.logo-sub {
    color: #A18D7B;
    font-size: 9px;
    letter-spacing: 2px;
    font-weight: 700;
}

.navlinks {
    display: flex;
    gap: 18px;
    align-items: center;
    flex-wrap: wrap;
}

.navlinks a {
    color: #72553F !important;
    font-size: 11px;
    font-weight: 800;
    text-decoration: none !important;
}

.navlinks a:hover {
    color: #B1845F !important;
}

/* HERO SECTION */

.hero {
    overflow: hidden;
    border-radius: 28px;
    border: 1px solid rgba(105,75,52,.16);
    background:
        linear-gradient(100deg,rgba(245,239,229,.97),rgba(237,226,211,.88)),
        url('https://images.unsplash.com/photo-1494438639946-1ebd1d20bf85?auto=format&fit=crop&w=1800&q=85') center/cover;
    padding: 65px 52px;
    min-height: 370px;
    box-shadow: 0 22px 60px rgba(82,55,35,.10);
}

.eyebrow, .kicker {
    color: #9B7253;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.5px;
}

.hero h1 {
    font-size: clamp(38px,5vw,65px);
    line-height: 1.12;
    max-width: 750px;
    margin: 17px 0;
}

.gradient-text {
    background: linear-gradient(90deg,#6B4732,#A77A56,#C39B76);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero-copy {
    max-width: 620px;
    color: #796452;
    font-size: 15px;
    line-height: 1.8;
}

.pills {
    display: flex;
    gap: 9px;
    flex-wrap: wrap;
    margin-top: 24px;
}

.pill {
    padding: 8px 13px;
    border-radius: 30px;
    border: 1px solid rgba(139,98,72,.22);
    background: rgba(196,164,132,.19);
    color: #72513B;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

/* SECTION HEADINGS */

.section {
    padding-top: 58px;
    scroll-margin-top: 22px;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 34px;
    font-weight: 700;
    margin: 7px 0 5px;
    color: #493326;
}

.section-desc {
    color: #8B7767;
    font-size: 13px;
    line-height: 1.7;
    max-width: 760px;
    margin-bottom: 22px;
}

/* CARDS */

.glass, .feature {
    background: #FFFCF7;
    border: 1px solid rgba(105,75,52,.13);
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 12px 35px rgba(82,55,35,.055);
}

.stat {
    min-height: 122px;
}

.stat-label {
    color: #A18D7B;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.6px;
}

.stat-value {
    font-family: 'Playfair Display';
    font-size: 32px;
    font-weight: 700;
    color: #493326;
    margin-top: 12px;
}

.stat-note {
    color: #95816E;
    font-size: 11px;
    margin-top: 3px;
}

.feature {
    min-height: 155px;
}

.feature-icon {
    width: 39px;
    height: 39px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #EDE2D3;
    color: #8B6248;
    font-size: 19px;
}

.feature h4 {
    font-size: 17px;
    margin: 13px 0 7px;
}

.feature p {
    font-size: 12px;
    line-height: 1.65;
    margin: 0;
    color: #8B7767;
}

/* RESULTS */

.result {
    padding: 22px;
    border-radius: 18px;
    background: linear-gradient(110deg,#F0E5D7,#E9D9C7);
    border: 1px solid rgba(139,98,72,.22);
    margin: 12px 0;
}

.result-label {
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    color: #9B7253;
}

.result-name {
    font-family: 'Playfair Display';
    font-size: 32px;
    font-weight: 700;
    color: #493326;
    margin-top: 7px;
}

.result-sub {
    color: #806A57;
    font-size: 12px;
    margin-top: 4px;
}

.note {
    color: #95816E;
    font-size: 10px;
    line-height: 1.6;
}

.image-caption {
    color: #806A57;
    font-size: 11px;
    margin-top: 8px;
    line-height: 1.6;
}

/* FOOTER */

.footer {
    margin-top: 65px;
    padding: 25px 0;
    border-top: 1px solid var(--line);
    text-align: center;
    color: #95816E;
    font-size: 11px;
}

/* INPUTS */

.stTextArea textarea,
.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #FFFCF7 !important;
    color: #493326 !important;
    border: 1px solid rgba(105,75,52,.22) !important;
    border-radius: 12px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #A77A56 !important;
    box-shadow: 0 0 0 1px #A77A56 !important;
}

.stButton>button,
.stDownloadButton>button {
    background: linear-gradient(105deg,#8B6248,#B58A65) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 12px !important;
    min-height: 44px;
    font-weight: 800;
    box-shadow: 0 8px 22px rgba(139,98,72,.17);
}

.stButton>button:hover,
.stDownloadButton>button:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

.stFileUploader section {
    background: #FFFCF7;
    border: 1px dashed rgba(139,98,72,.35);
    border-radius: 14px;
}

.stFileUploader label,
.stTextArea label,
.stSelectbox label {
    color: #72553F !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_assets():

    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    words = set(stopwords.words("english"))
    words -= {"not", "no", "nor"}

    return model, vectorizer, words, PorterStemmer()


try:

    model, vectorizer, stop_words, stemmer = load_assets()

except Exception as error:

    st.error(
        "Could not load the model. Make sure sentiment_model.pkl "
        "and tfidf_vectorizer.pkl are in the same folder as app.py."
    )

    st.exception(error)
    st.stop()


# ==========================================
# TEXT PREPROCESSING
# ==========================================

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


# ==========================================
# SENTIMENT PREDICTION
# ==========================================

def analyze(text):

    vector = vectorizer.transform([clean_text(text)])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    sentiment = LABELS.get(int(prediction), str(prediction))

    confidence = float(np.max(probabilities)) * 100

    return sentiment, confidence, probabilities, vector


# ==========================================
# REUSABLE FUNCTIONS
# ==========================================

def heading(kicker, title, description):

    st.markdown(
        f"""
        <div class="section">
            <div class="kicker">{kicker}</div>
            <div class="section-title">{title}</div>
            <div class="section-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig, height=300):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#806A57",
            size=11
        ),
        margin=dict(l=10,r=10,t=25,b=10),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(105,75,52,.09)"
    )

    fig.update_yaxes(
        gridcolor="rgba(105,75,52,.09)"
    )

    return fig


# ==========================================
# NAVIGATION AND HERO
# ==========================================

st.markdown("""
<div class="topbar">

    <div class="logo">
        <div class="logo-mark">✦</div>

        <div>
            <div class="logo-name">SENTI-X</div>
            <div class="logo-sub">SOCIAL INTELLIGENCE ENGINE</div>
        </div>
    </div>

    <div class="navlinks">
        <a href="#home">HOME</a>
        <a href="#analyzer">ANALYZER</a>
        <a href="#battle">BATTLE</a>
        <a href="#bulk">BULK LAB</a>
        <a href="#insights">INSIGHTS</a>
        <a href="#about">ABOUT</a>
    </div>

</div>

<div id="home"></div>

<div class="hero">

    <div class="eyebrow">
        ✦ INTELLIGENCE, BEYOND THE WORDS
    </div>

    <h1>
        Read the room.<br>
        <span class="gradient-text">
            Decode the emotion.
        </span>
    </h1>

    <div class="hero-copy">
        Turn everyday social media comments into meaningful
        sentiment insights. Explore what people feel with a
        machine-learning engine that classifies opinions as
        positive, neutral, or negative.
    </div>

    <div class="pills">
        <span class="pill">AI SENTIMENT ENGINE</span>
        <span class="pill">NLP + TF-IDF</span>
        <span class="pill">LOGISTIC REGRESSION</span>
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# STATISTICS
# ==========================================

s1,s2,s3 = st.columns(3)

stats = [
    ("FEATURE SPACE","10K","TF-IDF vocabulary features"),
    ("SENTIMENT CLASSES","03","Positive · Neutral · Negative"),
    ("CLASSIFIER","LR","Logistic Regression")
]

for col, item in zip([s1,s2,s3],stats):

    with col:

        st.markdown(
            f"""
            <div class="glass stat">
                <div class="stat-label">{item[0]}</div>
                <div class="stat-value">{item[1]}</div>
                <div class="stat-note">{item[2]}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# FEATURES
# ==========================================

heading(
    "THE EXPERIENCE",
    "One workspace. Multiple ways to investigate.",
    "Analyze a single comment, compare opinions, process a whole CSV, and inspect the words behind a prediction."
)

f1,f2,f3 = st.columns(3)

features = [
    ("✦","Instant sentiment scan","Paste a comment and see its predicted sentiment with class probability scores."),
    ("⚔","Sentiment face-off","Compare two messages side by side and inspect how their predictions differ."),
    ("▦","Bulk intelligence","Upload a CSV, analyze many comments together, and export the predictions.")
]

for col,item in zip([f1,f2,f3],features):

    with col:

        st.markdown(
            f"""
            <div class="feature">
                <div class="feature-icon">{item[0]}</div>
                <h4>{item[1]}</h4>
                <p>{item[2]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 01 - SENTIMENT ANALYZER
# ==========================================

st.markdown(
    '<div id="analyzer"></div>',
    unsafe_allow_html=True
)

heading(
    "01 / LIVE ANALYSIS",
    "The sentiment scanner",
    "Paste a social post, product review, or customer comment. SENTI-X will estimate its sentiment."
)

left,right = st.columns([1.05,.95])

with left:

    st.markdown(
        '<div class="glass"><div class="stat-label">INPUT CONSOLE</div>',
        unsafe_allow_html=True
    )

    single_text = st.text_area(
        "Paste your comment",
        placeholder="I absolutely love this product. The quality is amazing and delivery was super fast!",
        height=155,
        key="single"
    )

    scan = st.button(
        "✦  Scan sentiment",
        use_container_width=True
    )

    st.markdown(
        '<div class="note">Tip: a complete sentence with context can provide a more useful test.</div></div>',
        unsafe_allow_html=True
    )


with right:

    if scan:

        if not single_text.strip():

            st.warning("Enter a comment first.")

        else:

            sentiment,confidence,probs,_ = analyze(single_text)

            st.markdown(
                f"""
                <div class="glass">
                    <div class="stat-label">MODEL PREDICTION</div>

                    <div class="result">
                        <div class="result-label">DETECTED SENTIMENT</div>
                        <div class="result-name">{sentiment.upper()}</div>
                        <div class="result-sub">
                            Highest class probability: {confidence:.1f}%
                        </div>
                    </div>

                    <div class="note">
                        This is the model probability score, not a guarantee of correctness.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            prob_df = pd.DataFrame({
                "Sentiment":[LABELS[int(c)] for c in model.classes_],
                "Probability":probs
            })

            fig = px.bar(
                prob_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                color_discrete_map=COLORS
            )

            fig.update_yaxes(
                tickformat=".0%",
                range=[0,1.15]
            )

            st.plotly_chart(
                style_chart(fig,260),
                use_container_width=True
            )

            with st.expander("View cleaned text"):
                st.code(clean_text(single_text))

    else:

        st.markdown(
            """
            <div class="glass" style="min-height:295px">

                <div style="font-size:42px">◈</div>

                <div class="stat-label">
                    YOUR RESULTS WILL APPEAR HERE
                </div>

                <div style="font-family:Playfair Display;
                font-size:26px;color:#493326;font-weight:700;
                margin-top:12px">
                    Ready when you are.
                </div>

                <div class="stat-note" style="line-height:1.8;margin-top:8px">
                    Enter a comment and start a scan to reveal its sentiment breakdown.
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 02 - SENTIMENT COMPARISON
# ==========================================

st.markdown(
    '<div id="battle"></div>',
    unsafe_allow_html=True
)

heading(
    "02 / COMPARISON LAB",
    "Put two opinions head-to-head.",
    "Compare different comments and see how the classifier reads their tone."
)

ba,bb = st.columns(2)

with ba:

    text_a = st.text_area(
        "Comment A",
        placeholder="The service was excellent and the staff were kind.",
        height=110,
        key="battle_a"
    )

with bb:

    text_b = st.text_area(
        "Comment B",
        placeholder="I waited for hours and nobody helped me.",
        height=110,
        key="battle_b"
    )


if st.button(
    "⚔  Compare these comments",
    use_container_width=True
):

    if not text_a.strip() or not text_b.strip():

        st.warning("Enter both comments to compare.")

    else:

        ra = analyze(text_a)
        rb = analyze(text_b)

        c1,c2 = st.columns(2)

        for col,name,result in [
            (c1,"MESSAGE A",ra),
            (c2,"MESSAGE B",rb)
        ]:

            with col:

                st.markdown(
                    f"""
                    <div class="result">
                        <div class="result-label">{name}</div>
                        <div class="result-name">{result[0].upper()}</div>
                        <div class="result-sub">
                            Highest class probability: {result[1]:.1f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        compare_df = pd.DataFrame({
            "Comment":["Message A","Message B"],
            "Probability":[ra[1],rb[1]],
            "Sentiment":[ra[0],rb[0]]
        })

        fig = px.bar(
            compare_df,
            x="Comment",
            y="Probability",
            color="Sentiment",
            color_discrete_map=COLORS
        )

        st.plotly_chart(
            style_chart(fig,280),
            use_container_width=True
        )


# ==========================================
# 03 - BULK CSV ANALYSIS
# ==========================================

st.markdown(
    '<div id="bulk"></div>',
    unsafe_allow_html=True
)

heading(
    "03 / BATCH PROCESSING",
    "The bulk intelligence lab",
    "Upload a CSV file with a column of comments. Process the list and download the predictions."
)

uploaded = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

if uploaded is not None:

    try:

        input_df = pd.read_csv(uploaded)

        if input_df.empty:

            st.warning("This CSV has no rows.")

        else:

            st.success(f"Loaded {len(input_df):,} rows.")

            text_col = st.selectbox(
                "Choose the column containing comments",
                input_df.columns
            )

            if st.button(
                "✦  Analyze entire file",
                use_container_width=True
            ):

                records = []

                progress = st.progress(0)

                for i,value in enumerate(input_df[text_col]):

                    if pd.isna(value) or not str(value).strip():

                        records.append({
                            "comment":value,
                            "predicted_sentiment":"Empty",
                            "probability_percent":None
                        })

                    else:

                        label,confidence,_,_ = analyze(value)

                        records.append({
                            "comment":value,
                            "predicted_sentiment":label,
                            "probability_percent":round(confidence,2)
                        })

                    progress.progress((i+1)/len(input_df))

                st.session_state["senti_x_results"] = pd.DataFrame(records)

                st.success("Batch analysis completed.")

    except Exception as error:

        st.error("Could not read this CSV. Please check that it is valid.")
        st.exception(error)


if "senti_x_results" in st.session_state:

    results = st.session_state["senti_x_results"]

    valid = results[
        results["predicted_sentiment"].isin(
            ["Positive","Neutral","Negative"]
        )
    ]

    counts = valid["predicted_sentiment"].value_counts()

    c1,c2,c3 = st.columns(3)

    for col,name in [
        (c1,"Positive"),
        (c2,"Neutral"),
        (c3,"Negative")
    ]:

        with col:

            st.markdown(
                f"""
                <div class="glass stat">
                    <div class="stat-label">{name.upper()}</div>
                    <div class="stat-value">
                        {int(counts.get(name,0)):,}
                    </div>
                    <div class="stat-note">Predicted comments</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    if not valid.empty:

        pie_df = (
            valid["predicted_sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Comments")
        )

        fig = px.pie(
            pie_df,
            names="Sentiment",
            values="Comments",
            hole=.58,
            color="Sentiment",
            color_discrete_map=COLORS
        )

        st.plotly_chart(
            style_chart(fig,300),
            use_container_width=True
        )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇  Download predictions CSV",
        data=results.to_csv(index=False).encode("utf-8-sig"),
        file_name="senti_x_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================
# 04 - DATASET INSIGHTS
# ==========================================

st.markdown(
    '<div id="insights"></div>',
    unsafe_allow_html=True
)

heading(
    "04 / MODEL INSIGHTS",
    "A closer look at the engine",
    "Explore the training-set label distribution and inspect words contributing to one prediction."
)

dataset = pd.DataFrame({
    "Sentiment":["Negative","Neutral","Positive"],
    "Comments":[7093,20673,17849]
})

i1,i2 = st.columns(2)

with i1:

    st.markdown(
        """
        <div class="glass">
            <div class="stat-label">TRAINING DATASET</div>
            <div class="stat-value">45,615</div>
            <div class="stat-note">
                Rows from the training-label counts shared from Colab
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    fig = px.pie(
        dataset,
        names="Sentiment",
        values="Comments",
        hole=.6,
        color="Sentiment",
        color_discrete_map=COLORS
    )

    st.plotly_chart(
        style_chart(fig,290),
        use_container_width=True
    )

with i2:

    fig = px.bar(
        dataset,
        x="Sentiment",
        y="Comments",
        color="Sentiment",
        color_discrete_map=COLORS
    )

    st.plotly_chart(
        style_chart(fig,290),
        use_container_width=True
    )


# ==========================================
# EXPLAINABLE AI
# ==========================================

st.markdown("#### Explain a prediction")

explain_text = st.text_area(
    "Comment for word-level explanation",
    placeholder="I love the quality but the delivery was slow.",
    height=95,
    key="explain"
)

if st.button(
    "⌘  Inspect influential words",
    use_container_width=True
):

    if not explain_text.strip():

        st.warning("Enter a comment first.")

    elif not hasattr(model,"coef_"):

        st.info("This model does not expose linear coefficients.")

    else:

        sentiment,confidence,_,vec = analyze(explain_text)

        class_index = list(model.classes_).index(
            model.predict(vec)[0]
        )

        values = vec.toarray()[0]

        contributions = values * model.coef_[class_index]

        names = vectorizer.get_feature_names_out()

        order = np.argsort(np.abs(contributions))[::-1]

        rows = [
            {
                "Term":names[i],
                "Contribution":float(contributions[i])
            }
            for i in order
            if values[i] != 0
        ][:12]

        st.markdown(
            f"""
            <div class="result">
                <div class="result-label">PREDICTED CLASS</div>
                <div class="result-name">{sentiment.upper()}</div>
                <div class="result-sub">
                    Highest class probability: {confidence:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if rows:

            explain_df = pd.DataFrame(rows)

            explain_df["Direction"] = np.where(
                explain_df["Contribution"] >= 0,
                "Supports selected class",
                "Opposes selected class"
            )

            fig = px.bar(
                explain_df.sort_values("Contribution"),
                x="Contribution",
                y="Term",
                orientation="h",
                color="Direction",
                color_discrete_map={
                    "Supports selected class":"#71866B",
                    "Opposes selected class":"#A65F4F"
                }
            )

            st.plotly_chart(
                style_chart(fig,350),
                use_container_width=True
            )

        else:

            st.info(
                "No words matched the vectorizer vocabulary after preprocessing."
            )

        st.caption(
            "These are linear feature contributions for the selected Logistic Regression class, not causal explanations."
        )


# ==========================================
# 05 - ABOUT THE PROJECT
# ==========================================

st.markdown(
    '<div id="about"></div>',
    unsafe_allow_html=True
)

heading(
    "05 / THE PROJECT",
    "Built to make text more meaningful.",
    "SENTI-X combines natural language processing, machine learning, and interactive visual analytics in one experience."
)

im1,im2,im3 = st.columns(3)

images = [
    (
        "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=900&q=80",
        "DATA, MADE VISIBLE",
        "Turn patterns into readable insights."
    ),
    (
        "https://images.unsplash.com/photo-1451187580459-43490279c0fa?auto=format&fit=crop&w=900&q=80",
        "CONNECTED INTELLIGENCE",
        "Explore signals across digital conversations."
    ),
    (
        "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=900&q=80",
        "HUMAN-CENTRED DESIGN",
        "Make machine-learning results easier to explore."
    )
]

for col,item in zip([im1,im2,im3],images):

    with col:

        st.image(
            item[0],
            use_container_width=True
        )

        st.markdown(
            f"""
            <div class="image-caption">
                <b>{item[1]}</b><br>
                {item[2]}
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# TECHNOLOGIES
# ==========================================

t1,t2,t3,t4 = st.columns(4)

technologies = [
    ("PYTHON","Core application language"),
    ("NLTK","Text preprocessing tools"),
    ("TF-IDF","Text feature extraction"),
    ("SCIKIT-LEARN","Logistic Regression model")
]

for col,item in zip([t1,t2,t3,t4],technologies):

    with col:

        st.markdown(
            f"""
            <div class="glass">
                <div class="stat-label">{item[0]}</div>
                <div class="stat-note" style="margin-top:10px">
                    {item[1]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">

    <div style="font-family:Playfair Display;
    font-size:23px;color:#493326;font-weight:800;
    letter-spacing:2px">
        ✦ SENTI-X
    </div>

    <div style="margin-top:8px">
        THE SOCIAL INTELLIGENCE ENGINE
    </div>

    <div style="margin-top:5px">
        A machine-learning sentiment analysis project
        · Python · NLP · Streamlit
    </div>

</div>
""",unsafe_allow_html=True)
