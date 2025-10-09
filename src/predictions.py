import pickle
import os
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ----------------------------
# CONFIG
# ----------------------------
MAX_LEN = 40
MODEL_PATH = "artifacts/sarcasm_lstm.h5"
TOKENIZER_PATH = "artifacts/tokenizer.pkl"

# ----------------------------
# LOAD TOKENIZER
# ----------------------------
def load_tokenizer():
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError("❌ Tokenizer file not found. Run training first!")
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return tokenizer

# ----------------------------
# LOAD MODEL
# ----------------------------
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("❌ Model file not found. Run training first!")
    model = load_model(MODEL_PATH)
    return model

# ----------------------------
# PREDICT FUNCTION
# ----------------------------
def predict_sarcasm(texts):
    print("✅ Loading model and tokenizer...")
    model = load_trained_model()
    tokenizer = load_tokenizer()

    seqs = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    preds = model.predict(padded)
    results = ["Sarcastic 😏" if p > 0.5 else "Not Sarcastic 🙂" for p in preds]

    for t, r, p in zip(texts, results, preds):
        print(f"\n🗨️ Text: {t}")
        print(f"🔹 Prediction: {r} (prob={float(p):.2f})")

# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    sample_texts = [
        "Wow, I just love waiting in traffic for hours!",
        "The movie was really good and inspiring.",
        "Oh great, another Monday morning meeting!"
    ]
    predict_sarcasm(sample_texts)
