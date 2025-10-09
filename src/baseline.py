# src/baseline.py
"""
Baseline models for Sarcasm Detection:
 - auto-detects text & label columns from processed CSV
 - trains Logistic Regression and Multinomial Naive Bayes (TF-IDF features)
 - saves models and vectorizer into models/
 - saves metrics CSV and comparison bar chart into artifacts/
"""

import os
import pprint
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)

# -----------------------
# Config / paths
# -----------------------
RAW_CANDIDATES = [
    "data/processed/sarcasm_cleaned.csv",
    "data/processed/train.csv",
    "data/processed/test.csv",
    "data/raw/Sarcasm_Headlines_Dataset.json"  # fallback if user left it
]

ARTIFACTS_DIR = "artifacts"
MODELS_DIR = "models"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RESULTS_CSV = os.path.join(ARTIFACTS_DIR, "baseline_results.csv")
PLOT_PATH = os.path.join(ARTIFACTS_DIR, "baseline_comparison_bar.png")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "logistic_regression.pkl")
NB_MODEL_PATH = os.path.join(MODELS_DIR, "naive_bayes.pkl")

# -----------------------
# 1) Load dataset (auto-detect)
# -----------------------
def find_and_load():
    for p in RAW_CANDIDATES:
        if os.path.exists(p):
            try:
                if p.lower().endswith(".csv"):
                    df = pd.read_csv(p)
                elif p.lower().endswith(".json") or p.lower().endswith(".jsonl"):
                    df = pd.read_json(p, lines=True)
                else:
                    continue
                if df.shape[0] > 0:
                    return df, p
            except Exception:
                # try next file
                continue
    raise FileNotFoundError("No input file found. Put your processed CSV at data/processed/sarcasm_cleaned.csv")

df, used_path = find_and_load()
print(f"Loaded dataset from: {used_path}  (shape={df.shape})")

# preview columns
print("Columns available:", list(df.columns))

# -----------------------
# 2) detect text & label columns
# -----------------------
def detect_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    # fuzzy fallback: contains check
    lower_cols = [col.lower() for col in columns]
    for cand in candidates:
        for i, col in enumerate(columns):
            if cand in col.lower():
                return columns[i]
    return None

text_candidates = ["headline", "text", "tweet", "content", "body", "sentence"]
label_candidates = ["is_sarcastic", "label", "target", "sarcastic", "class"]

text_col = detect_column(df.columns, text_candidates)
label_col = detect_column(df.columns, label_candidates)

if text_col is None or label_col is None:
    raise ValueError(
        "Could not auto-detect text/label columns. Expected one of "
        f"text candidates={text_candidates}, label candidates={label_candidates}. "
        f"Found columns: {list(df.columns)}"
    )

print(f"Using text column: '{text_col}'  |  label column: '{label_col}'")

# ensure label numeric 0/1
def normalize_label(v):
    if pd.isna(v):
        return 0
    if isinstance(v, (int, np.integer)):
        return int(v)
    s = str(v).strip().lower()
    if s in {"1","true","yes","y","sarcastic","s","1.0"}:
        return 1
    if s in {"0","false","no","n","not_sarcastic","non","0.0"}:
        return 0
    try:
        f = float(s)
        return 1 if f >= 0.5 else 0
    except Exception:
        return 0

df = df[[text_col, label_col]].dropna(subset=[text_col]).drop_duplicates(subset=[text_col]).reset_index(drop=True)
df["text"] = df[text_col].astype(str)
df["label"] = df[label_col].apply(normalize_label).astype(int)

print("After cleaning: total samples =", len(df))
print("Label distribution:\n", df["label"].value_counts())

# -----------------------
# 3) train/val split
# -----------------------
X = df["text"].values
y = df["label"].values

# stratify when possible
try:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except Exception:
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

print(f"Train/Val sizes: {len(X_train)} / {len(X_val)}")

# -----------------------
# 4) TF-IDF features
# -----------------------
print("Fitting TF-IDF vectorizer...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

# save TF-IDF
joblib.dump(tfidf, TFIDF_PATH)
print(f"Saved TF-IDF vectorizer -> {TFIDF_PATH}")

# -----------------------
# 5) Train baseline models
# -----------------------
results = []

# Logistic Regression
print("\nTraining Logistic Regression...")
lr = LogisticRegression(max_iter=1000, solver="liblinear")
lr.fit(X_train_tfidf, y_train)
y_pred_lr = lr.predict(X_val_tfidf)
y_proba_lr = lr.predict_proba(X_val_tfidf)[:, 1] if hasattr(lr, "predict_proba") else None

acc_lr = accuracy_score(y_val, y_pred_lr)
prec_lr = precision_score(y_val, y_pred_lr, zero_division=0)
rec_lr = recall_score(y_val, y_pred_lr, zero_division=0)
f1_lr = f1_score(y_val, y_pred_lr, zero_division=0)
auc_lr = roc_auc_score(y_val, y_proba_lr) if y_proba_lr is not None else np.nan

print("LogReg classification report:")
print(classification_report(y_val, y_pred_lr, digits=4))
print("Confusion matrix:\n", confusion_matrix(y_val, y_pred_lr))

results.append({
    "Model": "Logistic Regression",
    "Accuracy": round(acc_lr, 4),
    "Precision": round(prec_lr, 4),
    "Recall": round(rec_lr, 4),
    "F1-Score": round(f1_lr, 4),
    "AUC": round(float(auc_lr), 4) if not np.isnan(auc_lr) else ""
})

joblib.dump(lr, LR_MODEL_PATH)
print(f"Saved Logistic Regression -> {LR_MODEL_PATH}")

# Naive Bayes
print("\nTraining Multinomial Naive Bayes...")
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
y_pred_nb = nb.predict(X_val_tfidf)
y_proba_nb = nb.predict_proba(X_val_tfidf)[:, 1] if hasattr(nb, "predict_proba") else None

acc_nb = accuracy_score(y_val, y_pred_nb)
prec_nb = precision_score(y_val, y_pred_nb, zero_division=0)
rec_nb = recall_score(y_val, y_pred_nb, zero_division=0)
f1_nb = f1_score(y_val, y_pred_nb, zero_division=0)
auc_nb = roc_auc_score(y_val, y_proba_nb) if y_proba_nb is not None else np.nan

print("NB classification report:")
print(classification_report(y_val, y_pred_nb, digits=4))
print("Confusion matrix:\n", confusion_matrix(y_val, y_pred_nb))

results.append({
    "Model": "Naive Bayes",
    "Accuracy": round(acc_nb, 4),
    "Precision": round(prec_nb, 4),
    "Recall": round(rec_nb, 4),
    "F1-Score": round(f1_nb, 4),
    "AUC": round(float(auc_nb), 4) if not np.isnan(auc_nb) else ""
})

joblib.dump(nb, NB_MODEL_PATH)
print(f"Saved Naive Bayes -> {NB_MODEL_PATH}")

# -----------------------
# 6) Save results CSV
# -----------------------
results_df = pd.DataFrame(results)
results_df.to_csv(RESULTS_CSV, index=False)
print(f"\nSaved baseline metrics -> {RESULTS_CSV}")
pprint.pprint(results_df.to_dict(orient="records"))

# -----------------------
# 7) Plot comparison bar chart (Accuracy, Precision, F1)
# -----------------------
print("\nSaving comparison bar chart...")

# choose metrics to plot (AUC may be missing for some)
plot_metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
n = len(results_df)
x = np.arange(n)
width = 0.2

fig, ax = plt.subplots(figsize=(8, 5))
for i, metric in enumerate(plot_metrics):
    vals = results_df[metric].astype(float).values
    ax.bar(x + (i - 1.5) * width, vals, width, label=metric)

ax.set_xticks(x)
ax.set_xticklabels(results_df["Model"].values)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
ax.set_title("Baseline Models Comparison")
ax.legend(loc="upper right")
ax.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=300)
plt.close(fig)
print(f"Saved plot -> {PLOT_PATH}")

print("\n✅ Baseline step complete. Artifacts saved in:", ARTIFACTS_DIR)
