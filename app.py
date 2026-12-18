
import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Load trained model
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words('english'))
stop_words -= {'not', 'no', 'nor'}

stemmer = PorterStemmer()

# Text preprocessing
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)

    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return ' '.join(tokens)


# Streamlit website
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Sentiment Analysis System")

st.write(
    "Enter a social media comment "
    "to predict its sentiment."
)

comment = st.text_area(
    "Enter your comment:",
    placeholder="This product is amazing!"
)

if st.button("Analyze Sentiment"):

    if not comment.strip():
        st.warning("Please enter a comment.")

    else:
        cleaned = preprocess_text(comment)

        if not cleaned.strip():
            st.warning("Please enter meaningful English text.")
        else:
            vector = tfidf.transform([cleaned])
            prediction = int(model.predict(vector)[0])

            labels = {
                0: "Negative 😠",
                1: "Neutral 😐",
                2: "Positive 😊"
            }

            st.subheader("Prediction Result")

            if prediction == 0:
                st.error(labels[prediction])
            elif prediction == 1:
                st.info(labels[prediction])
            else:
                st.success(labels[prediction])

            if hasattr(model, "predict_proba"):
                confidence = max(
                    model.predict_proba(vector)[0]
                ) * 100

                st.write(
                    f"Confidence: {confidence:.2f}%"
                )

                st.progress(float(confidence / 100))
