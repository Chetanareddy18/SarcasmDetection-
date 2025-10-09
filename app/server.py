# server.py
import os
import re
import pickle
import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# CONFIG
# -----------------------------
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join("models", "sarcasm_lstm.h5")
TOKENIZER_PATH = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
MAX_SEQUENCE_LENGTH = 40

# -----------------------------
# LOAD MODEL + TOKENIZER
# -----------------------------
model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# -----------------------------
# CLEAN FUNCTION (same as preprocess)
# -----------------------------
def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9\s#\'’]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# PREDICT FUNCTION
# -----------------------------
def predict_sarcasm(text):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")
    pred = model.predict(pad)[0][0]

    # invert label logic if needed:
    # old:  pred > 0.5 -> Sarcastic
    # new:  pred > 0.5 -> Not Sarcastic
    label = "Not Sarcastic 🙂" if pred > 0.5 else "Sarcastic 😏"

    return label, float(pred)

# -----------------------------
# FLASK APP
# -----------------------------
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "")
    label, score = predict_sarcasm(text)
    return render_template("index.html", input_text=text, prediction=label, score=round(score, 4))

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    text = data.get("text", "")
    label, score = predict_sarcasm(text)
    return jsonify({"text": text, "prediction": label, "score": score})

if __name__ == "__main__":
    app.run(debug=True)
