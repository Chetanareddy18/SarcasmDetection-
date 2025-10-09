# src/train.py
import os
import pickle
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from src.models import build_model
from src.preprocess import load_preprocessed_data

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def main():
    print("Loading preprocessed data...")
    X_train, X_val, y_train, y_val, vocab_size, seq_len = load_preprocessed_data()
    print("Shapes:", X_train.shape, X_val.shape, y_train.shape, y_val.shape)
    # compute class weights to handle imbalance
    class_weights_arr = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = dict(enumerate(class_weights_arr))
    print("Class weights:", class_weights)

    # Build model (tuned for stability)
    model = build_model(
    vocab_size=vocab_size, 
    sequence_length=seq_len,
    embedding_dim=128, 
    filters=64,            # reduce filters to 64
    kernel_size=3, 
    dense_units=32,        # reduce dense layer
    dropout_rate=0.6,      # increase dropout
    l2_reg=1e-5,           # reduce regularization slightly
    lr=5e-5                # slightly lower learning rate
)

    
    # model = build_model(vocab_size=vocab_size, sequence_length=seq_len,
    #                     embedding_dim=128, filters=128, kernel_size=3,
    #                     dense_units=64, dropout_rate=0.5, l2_reg=1e-4, lr=1e-4)

    model.build(input_shape=(None, seq_len))
    model.summary()

    # Callbacks
    MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1)
    ]

    # Training hyperparams
    EPOCHS = 8
    BATCH_SIZE = 128

    
    # EPOCHS = 12
    # BATCH_SIZE = 256  # larger batch reduces steps/epoch on CPU

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    # Save history
    history_path = os.path.join(ARTIFACTS_DIR, "history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump(history.history, f)
    # Also save final model (native Keras format)
    model.save(os.path.join(ARTIFACTS_DIR, "final_model.keras"))
    print("Training complete. Best model: ", MODEL_PATH)
    print("History saved:", history_path)

if __name__ == "__main__":
    main()
