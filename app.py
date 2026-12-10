
import re
import joblib
import streamlit as st
from nltk.stem import PorterStemmer
MODEL_PATH = "best_naive_bayes_model.joblib"
VECTORIZER_PATH = "best_vectorizer.joblib"
CONFIG_PATH = "preprocessing_config.joblib"
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
config = joblib.load(CONFIG_PATH)
STOP_WORDS = set(config["stop_words"])
stemmer = PorterStemmer()
def preprocess_review(text):
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [
        stemmer.stem(word)
        for word in text.split()
        if word not in STOP_WORDS and len(word) > 1
    ]
    return " ".join(tokens)

st.set_page_config(page_title="Restaurant Review Sentiment Analysis", page_icon="🍽️")
st.title("🍽️ Restaurant Review Sentiment Analysis")
st.write("Enter a restaurant review to predict whether it is positive or negative.")

def clear_review():
    st.session_state["review_input"] = ""

review = st.text_area(
    "Enter your restaurant review:",
    height=140,
    key="review_input",
    placeholder="Example: The food was delicious and the service was excellent."
)

if st.button("Predict Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = preprocess_review(review)
        if not cleaned:
            st.warning("The review has no usable words after preprocessing. Please enter a longer review.")
        else:
            features = vectorizer.transform([cleaned])
            prediction = int(model.predict(features)[0])
            probabilities = model.predict_proba(features)[0]
            class_index = {label: i for i, label in enumerate(model.classes_)}
            negative_prob = float(probabilities[class_index[0]])
            positive_prob = float(probabilities[class_index[1]])

            if prediction == 1:
                st.success("Predicted Sentiment: Positive 😊")
            else:
                st.error("Predicted Sentiment: Negative 😞")

            st.subheader("Prediction probabilities")
            st.write(f"Positive: {positive_prob:.2%}")
            st.progress(positive_prob)
            st.write(f"Negative: {negative_prob:.2%}")
            st.progress(negative_prob)

st.button("Clear input", on_click=clear_review)

st.caption("Prediction probabilities are model estimates, not guarantees.")
