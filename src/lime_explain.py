# src/lime_explain.py
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from lime.lime_text import LimeTextExplainer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --------------------------
# CONFIG
# --------------------------
MAX_LEN = 40
MODEL_PATH = "artifacts/sarcasm_lstm.keras"   # your saved model
TOKENIZER_PATH = "artifacts/tokenizer.pkl"

# --------------------------
# LOAD MODEL & TOKENIZER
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
# LIME EXPLANATION
# --------------------------
def explain_text(sample_text):
    model, tokenizer = load_artifacts()

    # Wrap prediction function for LIME
    def predict_fn(texts):
        seqs = tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(seqs, maxlen=MAX_LEN, padding='post', truncating='post')
        preds = model.predict(padded)

        # ensure 2D shape: (n_samples, 2) for LIME
        if preds.ndim == 1 or preds.shape[1] == 1:
            preds = np.hstack([1 - preds, preds])
        return preds

    # Create LIME explainer
    explainer = LimeTextExplainer(class_names=["Not Sarcastic", "Sarcastic"])

    print("🧠 Generating LIME explanation...")
    exp = explainer.explain_instance(
        sample_text,
        predict_fn,
        num_features=8
    )

    # Plot and save figure
    fig = exp.as_pyplot_figure()
    plt.title("LIME Explanation for Sarcasm Detection", fontsize=12)
    plt.tight_layout()
    os.makedirs("artifacts", exist_ok=True)
    out_path = os.path.join("artifacts", "lime_explanation.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"✅ LIME explanation saved → {out_path}")

    # Text summary
    print("\n📝 Words influencing prediction:")
    for word, weight in exp.as_list():
        print(f"  {word:15s} → {weight:+.4f}")

# --------------------------
# MAIN
# --------------------------
if __name__ == "__main__":
    sample = "Oh great, another rainy day when I forgot my umbrella."
    explain_text(sample)
