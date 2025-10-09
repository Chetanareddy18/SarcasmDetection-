# src/evaluate.py
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_fscore_support,
    accuracy_score
)
from tensorflow.keras.models import load_model
import json

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.keras")

def decode_sequence(seq, tokenizer):
    rev = {v: k for k, v in tokenizer.word_index.items()}
    return " ".join(rev.get(i, "") for i in seq if i != 0)

def save_plot(fig, name):
    """Save plots automatically in artifacts/"""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    path = os.path.join(ARTIFACTS_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    print(f"✅ Saved plot → {path}")

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run src.train first.")

    X_val = np.load(os.path.join(ARTIFACTS_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(ARTIFACTS_DIR, "y_val.npy"))

    model = load_model(MODEL_PATH)
    probs = model.predict(X_val, verbose=1).reshape(-1)
    preds = (probs >= 0.5).astype(int)

    print("\nClassification Report:")
    print(classification_report(y_val, preds, digits=4))
    cm = confusion_matrix(y_val, preds)
    print("Confusion Matrix:\n", cm)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_val, probs)
    roc_auc = auc(fpr, tpr)
    print(f"AUC: {roc_auc:.4f}")

    fig1 = plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    save_plot(fig1, "roc_curve.png")
    plt.show()

    # Confusion Matrix
    fig2 = plt.figure(figsize=(5,5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    classes = ["NOT SARC", "SARC"]
    plt.xticks(np.arange(len(classes)), classes)
    plt.yticks(np.arange(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="red", fontsize=12)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    save_plot(fig2, "confusion_matrix.png")
    plt.show()

    # Accuracy & Loss curves
    history_path = os.path.join(ARTIFACTS_DIR, "history.pkl")
    if os.path.exists(history_path):
        with open(history_path, "rb") as f:
            history = pickle.load(f)

        acc = history.get("accuracy", [])
        val_acc = history.get("val_accuracy", [])
        loss = history.get("loss", [])
        val_loss = history.get("val_loss", [])
        epochs = range(1, len(acc) + 1)

        # Accuracy curve
        fig3 = plt.figure(figsize=(8,5))
        plt.plot(epochs, acc, 'bo-', label="Train Accuracy")
        plt.plot(epochs, val_acc, 'ro-', label="Val Accuracy")
        plt.title("Training vs Validation Accuracy")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        save_plot(fig3, "accuracy_curve.png")
        plt.show()

        # Loss curve
        fig4 = plt.figure(figsize=(8,5))
        plt.plot(epochs, loss, 'bo-', label="Train Loss")
        plt.plot(epochs, val_loss, 'ro-', label="Val Loss")
        plt.title("Training vs Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        save_plot(fig4, "loss_curve.png")
        plt.show()
    else:
        print("No history.pkl found; skipping accuracy/loss plots.")

    # Save DL metrics (for comparison later)
    acc_score = accuracy_score(y_val, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_val, preds, average='binary')

    dl_metrics = {
        "Model": "LSTM_GRU",
        "Accuracy": round(acc_score, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "AUC": round(roc_auc, 4)
    }

    metrics_path = os.path.join(ARTIFACTS_DIR, "dl_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(dl_metrics, f, indent=4)
    print(f"\n💾 Saved DL metrics → {metrics_path}")

    # Sample decode
    tokenizer_path = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
    if os.path.exists(tokenizer_path):
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
        print("\nSample predictions (first 10 validation examples):")
        for i in range(min(10, X_val.shape[0])):
            text = decode_sequence(X_val[i], tokenizer)
            label = "SARC" if preds[i] == 1 else "NOT"
            print(f"{i+1}. {label} ({probs[i]:.3f}) | {text[:200]}")
    else:
        print("Tokenizer not found; skipping sample decode.")

if __name__ == "__main__":
    main()
