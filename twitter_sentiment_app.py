import streamlit as st
import tensorflow as tf
from joblib import load
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------
# Config
# ---------------------------
MAX_LEN = 100

# ---------------------------
# Load artifacts (cached)
# ---------------------------
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("sentiment_model.keras", compile=False)
    tokenizer = load("tokenizer.joblib")
    label_encoder = load("label_encoder.joblib")
    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_artifacts()

# ---------------------------
# Prediction function
# ---------------------------
def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    preds = model.predict(padded)[0]
    predicted_class = preds.argmax()
    confidence = preds[predicted_class]

    label_map = {
        0: "negative",
        1: "neutral",
        2: "positive"
    }

    sentiment = label_map.get(predicted_class, "unknown")

    return sentiment, confidence, preds

# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("💬 Twitter Sentiment Analysis (POC)")
st.write("Analyze sentiment using LSTM model")

user_input = st.text_area("Enter text:")

if st.button("Predict"):
    if user_input.strip():
        sentiment, confidence, probs = predict_sentiment(user_input)

        # Emoji mapping
        emoji_map = {
            "positive": "😊",
            "neutral": "😐",
            "negative": "😠"
        }

        st.subheader("Result")
        st.success(f"{sentiment.upper()} {emoji_map.get(sentiment, '')}")

        st.write(f"Confidence: **{confidence:.2%}**")

        # Debug probabilities (nice for POC)
        st.write("Class Probabilities:")
        st.json({
            "negative": float(probs[0]),
            "neutral": float(probs[1]),
            "positive": float(probs[2])
        })

    else:
        st.warning("Please enter some text.")

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("Sentiment Analysis using LSTM + Streamlit")