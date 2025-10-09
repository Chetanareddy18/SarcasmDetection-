import numpy as np
import pickle
import os
from tensorflow.keras.models import load_model

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "sarcasm_lstm.h5")

# Load data
X_test = np.load(os.path.join(ARTIFACTS_DIR, "X_test.npy"))
y_test = np.load(os.path.join(ARTIFACTS_DIR, "y_test.npy"))

# Load tokenizer
with open(os.path.join(ARTIFACTS_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

reverse_word_index = {v: k for k, v in tokenizer.word_index.items()}

def decode_text(sequence):
    return " ".join([reverse_word_index.get(i, "") for i in sequence if i != 0])

# Check label distribution
print("Label counts in test set:")
unique, counts = np.unique(y_test, return_counts=True)
print(dict(zip(unique, counts)))

# Load model
model = load_model(MODEL_PATH)
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

# Show 10 random examples
print("\n--- Sample Predictions ---")
for i in range(10):
    text = decode_text(X_test[i])
    print(f"\nExample {i+1}")
    print(f"Text: {text[:120]}...")
    print(f"True label: {y_test[i]}  |  Predicted: {y_pred[i][0]:.0f}  |  Prob: {y_pred_probs[i][0]:.3f}")
