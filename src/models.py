# src/models.py
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, SpatialDropout1D, Conv1D, GlobalMaxPool1D, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

def build_model(vocab_size=20000, sequence_length=40,
                embedding_dim=128, filters=128, kernel_size=3,
                dense_units=64, dropout_rate=0.5, l2_reg=1e-4, lr=1e-4):
    """
    Compact, robust model:
    Embedding -> SpatialDropout1D -> Conv1D -> GlobalMaxPool -> Dense -> Dropout -> Output
    Designed to be faster on CPU and generalize better than deep LSTM stacks.
    """
    inp = Input(shape=(sequence_length,), dtype="int32", name="input_ids")
    x = Embedding(input_dim=vocab_size, output_dim=embedding_dim, name="embedding")(inp)
    x = SpatialDropout1D(0.2)(x)
    x = Conv1D(filters=filters, kernel_size=kernel_size, padding="same", activation="relu")(x)
    x = GlobalMaxPool1D()(x)
    x = Dense(dense_units, activation="relu", kernel_regularizer=l2(l2_reg))(x)
    x = Dropout(dropout_rate)(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(learning_rate=lr), loss="binary_crossentropy", metrics=["accuracy"])
    return model
