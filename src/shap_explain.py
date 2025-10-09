# src/shap_explain.py

import numpy as np
import pickle
import os
import shap
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------
# CONFIG
# --------------------------
MAX_LEN = 40
MODEL_PATH = "artifacts/sarcasm_lstm.keras"   # ✅ correct model file
TOKENIZER_PATH = "artifacts/tokenizer.pkl"

# --------------------------
# LOAD MODEL + TOKENIZER
# --------------------------
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError("❌ Model or tokenizer not found. Train first!")

    print("✅ Loading model and tokenizer...")
    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

# --------------------------
# SHAP EXPLANATION FUNCTION
# --------------------------
def shap_explain(samples):
    model, tokenizer = load_artifacts()

    # Convert texts to padded sequences
    seqs = tokenizer.texts_to_sequences(samples)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    # Define prediction function for SHAP
    def predict_fn(x):
        return model.predict(x)

    # Use a subset of background data (first few samples)
    background = padded[:2]

    # Create SHAP explainer
    print("🧠 Generating SHAP explanations...")
    explainer = shap.Explainer(predict_fn, background)
    shap_values = explainer(padded)

    # Plot SHAP summary and save
    shap.summary_plot(shap_values, padded, show=False)
    plt.savefig("artifacts/shap_summary.png", bbox_inches="tight")
    plt.close()
    print("✅ SHAP summary plot saved to artifacts/shap_summary.png")

# --------------------------
# MAIN EXECUTION
# --------------------------
if __name__ == "__main__":
    texts = [
        "Wow, this traffic is so fast and smooth!",
        "I'm so thrilled to have more homework.",
        "What a pleasant surprise to have another Monday meeting.",
    ]
    shap_explain(texts)
