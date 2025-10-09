import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_PATH = "artifacts/sarcasm_lstm.h5"
TOKENIZER_PATH = "artifacts/tokenizer.pkl"
MAX_LEN = 40

@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()

st.title("🧠 DeepSarcasm Detector")
st.write("Enter a sentence to check if it's **sarcastic** or **not sarcastic**.")

text = st.text_input("Your sentence:")
if st.button("Analyze"):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    prediction = model.predict(padded)[0][0]
    label = "🤨 Sarcastic" if prediction > 0.5 else "🙂 Not Sarcastic"
    st.markdown(f"### Result: {label}")
    st.progress(float(prediction))
