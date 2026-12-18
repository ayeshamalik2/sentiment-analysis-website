
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
import plotly.express as px
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from collections import Counter

# =========================================================
# SENTI-X | SOCIAL INTELLIGENCE ENGINE
# =========================================================

st.set_page_config(
    page_title="SENTI-X | AI Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# MODEL PREPARATION
# =========================================================

@st.cache_resource
def load_assets():

    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    # Download NLTK resources if not already available.
    nltk.download("stopwords", quiet=True)

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        stop_words = set()

    # Preserve negation words.
    stop_words -= {"not", "no", "nor"}

    stemmer = PorterStemmer()

    return model, vectorizer, stop_words, stemmer


try:
    model, vectorizer, stop_words, stemmer = load_assets()

except Exception as e:
    st.error("Unable to load your trained model.")
    st.code(str(e))
    st.info(
        "Check that sentiment_model.pkl and "
        "tfidf_vectorizer.pkl are in the repository root."
    )
    st.stop()


# Standard TweetEval sentiment label mapping.
LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

COLORS = {
    "Negative": "#EF6475",
    "Neutral": "#E9AC4D",
    "Positive": "#36B98A"
}

ICONS = {
    "Negative": "🔴",
    "Neutral": "🟡",
    "Positive": "🟢"
}


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)

    # Keep letters and apostrophes.
    text = re.sub(r"[^a-zA-Z\s']", " ", text)

    tokens = re.findall(r"[a-zA-Z']+", text)

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


# =========================================================
# PREDICTION ENGINE
# =========================================================

def analyze(text):

    processed_text = clean_text(text)

    vector = vectorizer.transform([processed_text])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    sentiment = LABELS.get(
        int(prediction),
        str(prediction)
    )

    confidence = float(np.max(probabilities)) * 100

    return sentiment, confidence, probabilities, vector


def get_probability_dataframe(probabilities):

    return pd.DataFrame({
        "Sentiment": [
            LABELS.get(int(c), str(c))
            for c in model.classes_
        ],
        "Probability": probabilities
    })


# =========================================================
# PREMIUM WEBSITE DESIGN
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background: #F6F7FB;
    color: #25263D;
    font-family: 'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EAEAF2;
}

section[data-testid="stSidebar"] h1 {
    color: #5949CE !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

section[data-testid="stSidebar"] p {
    color: #85899E;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #4D5067;
    font-weight: 600;
}

/* Main hero */

.hero {
    background: linear-gradient(
        115deg,
        #5042C6,
        #7161DF,
        #9588EF
    );
    padding: 38px 42px;
    border-radius: 23px;
    margin-bottom: 32px;
    box-shadow: 0 12px 30px rgba(83,69,205,0.14);
}

.hero h1 {
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif;
    font-size: 45px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin-bottom: 5px;
}

.hero p {
    color: #F0EDFF !important;
    font-size: 16px;
}

.hero-tag {
    display: inline-block;
    margin-top: 12px;
    padding: 8px 15px;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.28);
    border-radius: 30px;
    color: white;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* Section labels */

.section-label {
    color: #7968D9;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.muted {
    color: #85899E;
    font-size: 14px;
}

/* Metric cards */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #EAEAF3;
    border-radius: 18px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(32,36,58,0.035);
    transition: 0.2s ease;
}

.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 25px rgba(32,36,58,0.08);
}

.metric-label {
    color: #85899E;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.metric-value {
    color: #5747C9;
    font-family: 'Manrope', sans-serif;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

/* White information cards */

.info-card {
    background: #FFFFFF;
    border: 1px solid #EAEAF3;
    border-radius: 18px;
    padding: 24px;
    min-height: 180px;
    box-shadow: 0 5px 18px rgba(32,36,58,0.035);
    margin-bottom: 15px;
}

.info-card h3 {
    color: #282941;
    font-size: 18px;
}

.info-card p {
    color: #85899E;
    font-size: 13px;
    line-height: 1.8;
}

/* Result cards */

.result-card {
    background: linear-gradient(135deg,#FFFFFF,#F0EEFF);
    border: 1px solid #E3DFFF;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(85,70,200,0.06);
}

.result-label {
    color: #5546C8;
    font-size: 30px;
    font-weight: 800;
}

/* Buttons */

div.stButton > button {
    background: linear-gradient(100deg,#5948CE,#8170E9);
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 46px;
    font-weight: 700;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #4535B8;
    color: white;
    border: none;
    box-shadow: 0 6px 16px rgba(85,70,200,0.2);
}

/* Text areas and inputs */

.stTextArea textarea,
.stTextInput input {
    background: white !important;
    color: #25263D !important;
    border: 1px solid #DEDFED !important;
    border-radius: 12px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 1px solid #7968DF !important;
}

/* Upload area */

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #B9AFE9;
    border-radius: 16px;
    padding: 18px;
}

/* Dataframes */

div[data-testid="stDataFrame"] {
    background: white;
    border: 1px solid #EAEAF3;
    border-radius: 14px;
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */

hr {
    border-color: #EAEAF3;
}

/* Hide Streamlit footer */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("# 🧠 SENTI-X")
st.sidebar.caption("SOCIAL INTELLIGENCE ENGINE")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "WORKSPACE",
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

st.sidebar.markdown("### SYSTEM STATUS")

st.sidebar.success("AI MODEL LOADED")

st.sidebar.caption("Algorithm: Logistic Regression")
st.sidebar.caption("Feature extraction: TF-IDF")
st.sidebar.caption("Feature count: 10,000")
st.sidebar.caption("Classification: 3 classes")

st.sidebar.markdown("---")

st.sidebar.caption(
    "SENTI-X © Social Intelligence Project"
)


# =========================================================
# PREMIUM HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div style="
        font-size:12px;
        font-weight:800;
        letter-spacing:2px;
        color:#EAE6FF;">
        ✦ INTELLIGENCE PLATFORM
    </div>

    <h1>SENTI-X</h1>

    <p>
        Understand the emotions behind every conversation.
    </p>

    <div class="hero-tag">
        ● AI SYSTEM ONLINE &nbsp; | &nbsp; MACHINE LEARNING
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 1. COMMAND CENTER
# =========================================================

if page == "Command Center":

    st.markdown(
        '<div class="section-label">OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.title("Your Intelligence Dashboard")

    st.markdown(
        '<p class="muted">A central view of your sentiment analysis engine.</p>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("AI ALGORITHM", "Logistic Regression", "🧠"),
        ("DATASET RECORDS", "45,615", "📚"),
        ("TF-IDF FEATURES", "10,000", "⚡"),
        ("SENTIMENT CLASSES", "03", "🎯")
    ]

    for col, (label, value, icon) in zip(
        [c1,c2,c3,c4],
        metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:23px;">{icon}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.5,1])

    with left:

        st.markdown("""
        <div class="info-card">
            <div class="section-label">ABOUT YOUR AI</div>

            <h3 style="margin-top:15px;">
                Turning words into insights.
            </h3>

            <p>
                SENTI-X uses machine learning and Natural Language
                Processing to identify the emotional tone of social
                media comments.
            </p>

            <p style="color:#5949CE;font-weight:700;">
                TF-IDF + Logistic Regression
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="info-card">
            <div class="section-label">CLASSIFICATION SYSTEM</div>

            <h3 style="margin-top:15px;">
                Three emotions. One engine.
            </h3>

            <p>🔴 <b>Negative</b> — Unfavorable tone</p>
            <p>🟡 <b>Neutral</b> — Informational tone</p>
            <p>🟢 <b>Positive</b> — Favorable tone</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Explore your workspace")

    st.caption(
        "Choose an intelligence module from the navigation sidebar."
    )

    modules = [
        ("🎯","AI Analysis Studio",
         "Predict the sentiment of individual comments."),

        ("⚔️","Sentiment Battle Arena",
         "Compare the emotional tone of two comments."),

        ("📁","Dataset Intelligence",
         "Analyze entire CSV datasets."),

        ("📊","Intelligence Observatory",
         "Explore sentiment patterns and visualizations."),

        ("🔍","Explainable AI Lab",
         "Discover which words influence predictions."),

        ("🧬","About SENTI-X",
         "Learn about the model and technologies.")
    ]

    for start in range(0,6,3):

        cols = st.columns(3)

        for col, item in zip(
            cols,
            modules[start:start+3]
        ):

            icon, title, description = item

            with col:

                st.markdown(f"""
                <div class="info-card">
                    <div style="font-size:28px;">{icon}</div>

                    <h3 style="margin-top:12px;">
                        {title}
                    </h3>

                    <p>{description}</p>
                </div>
                """, unsafe_allow_html=True)


# =========================================================
# 2. AI ANALYSIS STUDIO
# =========================================================

elif page == "AI Analysis Studio":

    st.markdown(
        '<div class="section-label">PREDICTION CENTER</div>',
        unsafe_allow_html=True
    )

    st.title("AI Analysis Studio")

    st.markdown(
        '<p class="muted">Analyze a comment and discover its predicted emotional tone.</p>',
        unsafe_allow_html=True
    )

    comment = st.text_area(
        "ENTER YOUR SOCIAL MEDIA COMMENT",
        placeholder="Example: I absolutely love this amazing product!",
        height=160
    )

    if st.button(
        "✨ ANALYZE SENTIMENT",
        use_container_width=True
    ):

        if not comment.strip():

            st.warning("Please enter a comment first.")

        else:

            sentiment, confidence, probabilities, vector = analyze(comment)

            st.markdown("### Prediction Result")

            st.markdown(f"""
            <div class="result-card">

                <div style="font-size:35px;">
                    {ICONS[sentiment]}
                </div>

                <div class="result-label">
                    {sentiment}
                </div>

                <p style="color:#85899E;">
                    Model probability score: {confidence:.2f}%
                </p>

            </div>
            """, unsafe_allow_html=True)

            st.markdown("### Sentiment Probability")

            probability_df = get_probability_dataframe(
                probabilities
            )

            fig = px.bar(
                probability_df,
                x="Sentiment",
                y="Probability",
                color="Sentiment",
                color_discrete_map=COLORS,
                range_y=[0,1],
                text_auto=".1%"
            )

            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Model probabilities are not guaranteed to be calibrated confidence."
            )

            st.session_state["last_analysis"] = {
                "comment": comment,
                "sentiment": sentiment,
                "confidence": confidence
            }

            st.success("Analysis completed successfully.")


# =========================================================
# 3. SENTIMENT BATTLE ARENA
# =========================================================

elif page == "Sentiment Battle Arena":

    st.markdown(
        '<div class="section-label">COMPARISON CENTER</div>',
        unsafe_allow_html=True
    )

    st.title("Sentiment Battle Arena")

    st.markdown(
        '<p class="muted">Compare two comments using your trained AI model.</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Comment A")

        text1 = st.text_area(
            "First comment",
            placeholder="I love this service!",
            height=150,
            key="battle_a"
        )

    with col2:

        st.markdown("### Comment B")

        text2 = st.text_area(
            "Second comment",
            placeholder="This service is terrible.",
            height=150,
            key="battle_b"
        )

    if st.button(
        "⚡ COMPARE COMMENTS",
        use_container_width=True
    ):

        if not text1.strip() or not text2.strip():

            st.warning("Please enter both comments.")

        else:

            s1, p1, _, _ = analyze(text1)
            s2, p2, _, _ = analyze(text2)

            a, b = st.columns(2)

            with a:

                st.markdown(f"""
                <div class="result-card">
                    <h3>COMMENT A</h3>
                    <div class="result-label">
                        {ICONS[s1]} {s1}
                    </div>
                    <p>Model probability: {p1:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            with b:

                st.markdown(f"""
                <div class="result-card">
                    <h3>COMMENT B</h3>
                    <div class="result-label">
                        {ICONS[s2]} {s2}
                    </div>
                    <p>Model probability: {p2:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### Comparison Summary")

            if s1 == s2:

                st.info(
                    "Both comments have the same predicted sentiment."
                )

            else:

                st.success(
                    f"Comment A is {s1}, while Comment B is {s2}."
                )


# =========================================================
# 4. DATASET INTELLIGENCE
# =========================================================

elif page == "Dataset Intelligence":

    st.markdown(
        '<div class="section-label">BULK PROCESSING</div>',
        unsafe_allow_html=True
    )

    st.title("Dataset Intelligence")

    st.markdown(
        '<p class="muted">Upload a CSV file to analyze multiple social media comments.</p>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "UPLOAD YOUR CSV DATASET",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:

                st.warning("Your CSV file is empty.")

            else:

                st.markdown("### Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                st.markdown("### Dataset Information")

                a,b,c = st.columns(3)

                a.metric("Total Rows", len(df))
                b.metric("Total Columns", len(df.columns))
                c.metric(
                    "Missing Cells",
                    int(df.isna().sum().sum())
                )

                text_column = st.selectbox(
                    "Select the column containing comments",
                    df.columns
                )

                if st.button(
                    "🚀 ANALYZE COMPLETE DATASET",
                    use_container_width=True
                ):

                    working = df.copy()

                    working[text_column] = (
                        working[text_column]
                        .fillna("")
                        .astype(str)
                    )

                    valid = working[text_column].str.strip().ne("")

                    result_sentiments = []
                    result_probabilities = []

                    valid_indices = working.index[valid].tolist()

                    progress = st.progress(0)

                    total = len(valid_indices)

                    for i, idx in enumerate(valid_indices):

                        text = working.at[idx, text_column]

                        sentiment, confidence, _, _ = analyze(text)

                        result_sentiments.append(
                            (idx, sentiment)
                        )

                        result_probabilities.append(
                            (idx, round(confidence,2))
                        )

                        progress.progress(
                            (i+1)/total if total else 1.0
                        )

                    sentiment_map = dict(result_sentiments)
                    probability_map = dict(result_probabilities)

                    working["Predicted Sentiment"] = [
                        sentiment_map.get(idx, "Empty")
                        for idx in working.index
                    ]

                    working["Model Probability (%)"] = [
                        probability_map.get(idx, np.nan)
                        for idx in working.index
                    ]

                    st.session_state["bulk_results"] = working
                    st.session_state["bulk_text_column"] = text_column

                    st.success(
                        f"Analysis completed for {total:,} comments."
                    )

        except Exception as e:

            st.error("Unable to process this CSV file.")
            st.code(str(e))

    if "bulk_results" in st.session_state:

        result_df = st.session_state["bulk_results"]

        st.markdown("### Analysis Results")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        counts = (
            result_df["Predicted Sentiment"]
            .value_counts()
            .reindex(
                ["Negative","Neutral","Positive","Empty"],
                fill_value=0
            )
        )

        a,b,c = st.columns(3)

        a.metric("Negative", int(counts["Negative"]))
        b.metric("Neutral", int(counts["Neutral"]))
        c.metric("Positive", int(counts["Positive"]))

        chart_counts = counts[counts.index != "Empty"]

        fig = px.pie(
            values=chart_counts.values,
            names=chart_counts.index,
            hole=0.55,
            color=chart_counts.index,
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        csv_data = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ DOWNLOAD COMPLETE ANALYSIS",
            data=csv_data,
            file_name="SENTI_X_Analysis_Report.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# 5. INTELLIGENCE OBSERVATORY
# =========================================================

elif page == "Intelligence Observatory":

    st.markdown(
        '<div class="section-label">DATA VISUALIZATION</div>',
        unsafe_allow_html=True
    )

    st.title("Intelligence Observatory")

    st.markdown(
        '<p class="muted">Discover patterns and insights from your analyzed comments.</p>',
        unsafe_allow_html=True
    )

    if "bulk_results" not in st.session_state:

        st.info(
            "Please upload and analyze a CSV dataset in Dataset Intelligence first."
        )

    else:

        df = st.session_state["bulk_results"]

        counts = (
            df["Predicted Sentiment"]
            .value_counts()
            .reindex(
                ["Negative","Neutral","Positive"],
                fill_value=0
            )
        )

        total = int(counts.sum())

        a,b,c,d = st.columns(4)

        a.metric("Total Analyzed", total)
        b.metric("Negative", int(counts["Negative"]))
        c.metric("Neutral", int(counts["Neutral"]))
        d.metric("Positive", int(counts["Positive"]))

        st.markdown("### Sentiment Distribution")

        chart_df = pd.DataFrame({
            "Sentiment": counts.index,
            "Comments": counts.values
        })

        fig = px.pie(
            chart_df,
            names="Sentiment",
            values="Comments",
            hole=0.58,
            color="Sentiment",
            color_discrete_map=COLORS
        )

        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Sentiment Comparison")

        fig2 = px.bar(
            chart_df,
            x="Sentiment",
            y="Comments",
            color="Sentiment",
            color_discrete_map=COLORS,
            text="Comments"
        )

        fig2.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.markdown("### Most Frequently Used Words")

        text_column = st.session_state.get(
            "bulk_text_column"
        )

        if text_column in df.columns:

            combined = " ".join(
                df[text_column]
                .fillna("")
                .astype(str)
                .tolist()
            )

            words = re.findall(
                r"\b[a-zA-Z]{3,}\b",
                combined.lower()
            )

            common_words = Counter(words).most_common(15)

            if common_words:

                word_df = pd.DataFrame(
                    common_words,
                    columns=["Word","Frequency"]
                )

                fig3 = px.bar(
                    word_df.sort_values("Frequency"),
                    x="Frequency",
                    y="Word",
                    orientation="h"
                )

                fig3.update_layout(
                    template="plotly_white",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig3,
                    use_container_width=True
                )


# =========================================================
# 6. EXPLAINABLE AI LAB
# =========================================================

elif page == "Explainable AI Lab":

    st.markdown(
        '<div class="section-label">MODEL INTERPRETABILITY</div>',
        unsafe_allow_html=True
    )

    st.title("Explainable AI Laboratory")

    st.markdown(
        '<p class="muted">Explore how individual text features contribute to a prediction.</p>',
        unsafe_allow_html=True
    )

    explanation_text = st.text_area(
        "ENTER A COMMENT",
        placeholder="I absolutely love this amazing product!",
        height=140
    )

    if st.button(
        "🧠 EXPLAIN AI PREDICTION",
        use_container_width=True
    ):

        if not explanation_text.strip():

            st.warning("Please enter a comment.")

        else:

            sentiment, confidence, probabilities, vector = analyze(
                explanation_text
            )

            class_index = list(model.classes_).index(
                model.predict(vector)[0]
            )

            if not hasattr(model, "coef_"):

                st.error(
                    "This model does not expose linear coefficients."
                )

            else:

                coefficients = model.coef_[class_index]

                feature_values = vector.toarray()[0]

                contributions = (
                    feature_values * coefficients
                )

                feature_names = np.array(
                    vectorizer.get_feature_names_out()
                )

                used_features = np.where(
                    feature_values != 0
                )[0]

                explanation = pd.DataFrame({
                    "Word / Feature": feature_names[used_features],
                    "Contribution": contributions[used_features]
                })

                explanation["Direction"] = np.where(
                    explanation["Contribution"] >= 0,
                    "Supports predicted class",
                    "Opposes predicted class"
                )

                explanation = (
                    explanation
                    .sort_values(
                        "Contribution",
                        key=abs,
                        ascending=False
                    )
                    .head(15)
                )

                st.markdown("### AI Prediction")

                st.markdown(f"""
                <div class="result-card">

                    <div class="result-label">
                        {ICONS[sentiment]} {sentiment}
                    </div>

                    <p>Model probability: {confidence:.2f}%</p>

                </div>
                """, unsafe_allow_html=True)

                st.markdown("### Important Words")

                if explanation.empty:

                    st.info(
                        "The comment did not contain recognized TF-IDF features."
                    )

                else:

                    fig = px.bar(
                        explanation.sort_values("Contribution"),
                        x="Contribution",
                        y="Word / Feature",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Supports predicted class":"#36B98A",
                            "Opposes predicted class":"#EF6475"
                        }
                    )

                    fig.update_layout(
                        template="plotly_white",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        explanation,
                        use_container_width=True
                    )

                st.caption(
                    "Feature contributions show the direction and relative "
                    "influence of TF-IDF features in the model's linear score. "
                    "They are not causal explanations."
                )


# =========================================================
# 7. ABOUT SENTI-X
# =========================================================

elif page == "About SENTI-X":

    st.markdown(
        '<div class="section-label">PROJECT INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.title("About SENTI-X")

    st.markdown("""
    <div class="info-card">

        <h3>🧠 Social Intelligence Engine</h3>

        <p>
        SENTI-X is a machine-learning-based sentiment analysis
        platform designed to identify the emotional tone of
        social media comments.
        </p>

        <p>
        It transforms unstructured text into three sentiment
        categories: Negative, Neutral and Positive.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Machine Learning Architecture")

    a,b,c = st.columns(3)

    with a:

        st.markdown("""
        <div class="info-card">
            <h3>📝 Text Processing</h3>
            <p>Text cleaning, stopword filtering and stemming.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:

        st.markdown("""
        <div class="info-card">
            <h3>⚡ TF-IDF</h3>
            <p>Transforms text into numerical feature vectors.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:

        st.markdown("""
        <div class="info-card">
            <h3>🤖 Classification</h3>
            <p>Logistic Regression predicts sentiment categories.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Streamlit",
            "Scikit-learn",
            "TF-IDF",
            "Pandas",
            "Plotly",
            "NLTK",
            "Joblib"
        ],
        "Purpose": [
            "Programming language",
            "Web application",
            "Machine learning",
            "Feature extraction",
            "Data processing",
            "Data visualization",
            "Text preprocessing",
            "Model storage"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Sentiment Categories")

    st.success("🟢 Positive — Favorable or approving sentiment.")
    st.warning("🟡 Neutral — Informational or neutral sentiment.")
    st.error("🔴 Negative — Unfavorable or critical sentiment.")

    st.markdown("---")

    st.markdown(
        "<center style='color:#85899E;'>"
        "SENTI-X | SOCIAL INTELLIGENCE ENGINE<br>"
        "Machine Learning Academic Project"
        "</center>",
        unsafe_allow_html=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="
    text-align:center;
    padding:25px;
    color:#9295A7;
    font-size:12px;
    border-top:1px solid #EAEAF3;
    margin-top:30px;">
    SENTI-X · SOCIAL INTELLIGENCE ENGINE
    <br>
    Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
