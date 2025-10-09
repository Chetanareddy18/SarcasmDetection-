from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

app = Flask(__name__)

# ------------------------------
# 🔹 Model & Tokenizer paths
# ------------------------------
MODEL_PATH = os.path.join("artifacts", "sarcasm_lstm.h5")
TOKENIZER_PATH = os.path.join("artifacts", "tokenizer.pkl")

# ------------------------------
# 🔹 Load model and tokenizer
# ------------------------------
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as handle:
        tokenizer = pickle.load(handle)
    print("✅ Model and tokenizer loaded successfully!")
except Exception as e:
    print("❌ Error loading model/tokenizer:", e)
    model, tokenizer = None, None

MAX_LEN = 40  # Adjust based on training


# ------------------------------
# 🔹 Routes
# ------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if not model or not tokenizer:
        return jsonify({'error': 'Model not loaded. Please check artifacts folder.'}), 500

    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'Please enter some text!'}), 400

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    pred = model.predict(padded)[0][0]
    label = "😏 Sarcastic" if pred > 0.5 else "🙂 Not Sarcastic"

    return jsonify({'response': f"{label} (confidence: {pred:.2f})"})


if __name__ == '__main__':
    app.run(debug=True)
