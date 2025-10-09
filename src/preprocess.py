# src/preprocess.py
import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
ARTIFACTS_DIR = "artifacts"
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

VOCAB_SIZE = 20000
SEQUENCE_LENGTH = 40
TEST_SIZE = 0.20
RANDOM_STATE = 42
UPSAMPLE_TRAIN = False  # set True if you prefer upsampling over class weights


# ---------- Text Cleaning ----------
def clean_text(text):
    if pd.isna(text):
        return ""
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)  # remove URLs
    t = re.sub(r"@\w+", " ", t)              # remove mentions
    t = re.sub(r"#", " ", t)                 # remove '#' but keep tag text
    t = re.sub(r"[^a-z0-9!?.',\"’\s-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ---------- Safe JSON Loader ----------
def load_jsonl_safe(path):
    try:
        return pd.read_json(path, lines=True)
    except Exception:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        return pd.DataFrame(rows)


# ---------- Dataset Loader ----------
def load_dataset(path):
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    elif path.endswith(".json") or path.endswith(".jsonl"):
        df = load_jsonl_safe(path)
    else:
        return None

    if df is None or df.shape[0] == 0:
        return None

    # Auto-detect text & label columns
    text_col = next((c for c in df.columns if any(k in c.lower() for k in ["text", "tweet", "headline", "body", "content"])), None)
    label_col = next((c for c in df.columns if any(k in c.lower() for k in ["label", "is_sarcastic", "sarcastic", "target", "class"])), None)

    if text_col is None or label_col is None:
        return None

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    return df


# ---------- Label Normalization ----------
def normalize_label(val):
    s = str(val).strip().lower()
    if s in {"1", "true", "t", "yes", "sarcastic", "s", "y"}:
        return 1
    if s in {"0", "false", "f", "no", "not_sarcastic", "n", "non"}:
        return 0
    try:
        f = float(s)
        return 1 if f >= 0.5 else 0
    except:
        return 0


# ---------- Main Preprocessing ----------
def main():
    files = os.listdir(RAW_DIR) if os.path.exists(RAW_DIR) else []
    dfs = []

    for fname in files:
        path = os.path.join(RAW_DIR, fname)
        if not os.path.isfile(path):
            continue
        if not (fname.endswith(".csv") or fname.endswith(".json") or fname.endswith(".jsonl")):
            continue
        df = load_dataset(path)
        if df is None:
            print(f"Skipping {fname}: couldn't auto-detect text/label columns.")
            continue
        print(f"Loaded {fname}: {df.shape}")
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError("No valid raw files found in data/raw/")

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.dropna(subset=["text"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    combined["text"] = combined["text"].astype(str).apply(clean_text)
    combined["label"] = combined["label"].apply(normalize_label)

    print("✅ Total samples after cleaning:", combined.shape)
    print("✅ Label distribution:\n", combined["label"].value_counts())

    # --- Save full cleaned dataset (for baseline models) ---
    combined.to_csv(os.path.join(PROCESSED_DIR, "sarcasm_cleaned.csv"), index=False)
    print("💾 Saved full cleaned dataset -> data/processed/sarcasm_cleaned.csv")

    # --- Train/Val Split ---
    X = combined["text"].values
    y = combined["label"].values
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    # --- Tokenization ---
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_raw)

    with open(os.path.join(ARTIFACTS_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(PROCESSED_DIR, "tokenizer.json"), "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())

    X_train_seq = tokenizer.texts_to_sequences(X_train_raw)
    X_val_seq = tokenizer.texts_to_sequences(X_val_raw)
    X_train = pad_sequences(X_train_seq, maxlen=SEQUENCE_LENGTH, padding="post", truncating="post")
    X_val = pad_sequences(X_val_seq, maxlen=SEQUENCE_LENGTH, padding="post", truncating="post")

    # --- Optional Upsampling ---
    if UPSAMPLE_TRAIN:
        train_df = pd.DataFrame({"text": X_train_raw, "label": y_train})
        counts = train_df["label"].value_counts()
        if len(counts) == 2:
            maj = counts.idxmax()
            nmaj = counts.max()
            df_min = train_df[train_df["label"] != maj]
            df_min_up = df_min.sample(n=nmaj, replace=True, random_state=RANDOM_STATE)
            df_maj = train_df[train_df["label"] == maj]
            train_df = pd.concat([df_maj, df_min_up], ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
            X_train = pad_sequences(tokenizer.texts_to_sequences(train_df["text"]), maxlen=SEQUENCE_LENGTH, padding="post")
            y_train = train_df["label"].values
        else:
            y_train = np.array(y_train)
    else:
        y_train = np.array(y_train)

    # --- Save artifacts ---
    np.save(os.path.join(ARTIFACTS_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(ARTIFACTS_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(ARTIFACTS_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(ARTIFACTS_DIR, "y_val.npy"), y_val)

    # --- Save sample CSVs ---
    pd.DataFrame({"text": X_train_raw[:200], "label": y_train[:200]}).to_csv(os.path.join(PROCESSED_DIR, "train_sample.csv"), index=False)
    pd.DataFrame({"text": X_val_raw[:200], "label": y_val[:200]}).to_csv(os.path.join(PROCESSED_DIR, "val_sample.csv"), index=False)

    print("✅ Preprocessing complete. Artifacts saved to:", ARTIFACTS_DIR)


# ---------- Utility Loader ----------
def load_preprocessed_data():
    tokenizer_path = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError("Tokenizer not found. Run preprocess first.")
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    vocab_size = min(len(tokenizer.word_index) + 1, VOCAB_SIZE)
    X_train = np.load(os.path.join(ARTIFACTS_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(ARTIFACTS_DIR, "X_val.npy"))
    y_train = np.load(os.path.join(ARTIFACTS_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(ARTIFACTS_DIR, "y_val.npy"))
    seq_len = X_train.shape[1]
    return X_train, X_val, y_train, y_val, vocab_size, seq_len


if __name__ == "__main__":
    main()
