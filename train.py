# train.py
import os, numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, InputLayer
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from data_prep import MODELS_DIR, FEATURES_DIR
import json

def load_data():
    X = np.load(os.path.join(FEATURES_DIR, "final_features.npy"))
    y_idx = np.load(os.path.join(FEATURES_DIR, "labels.npy"))
    # convert to categorical
    from tensorflow.keras.utils import to_categorical
    breeds = json.load(open(os.path.join(FEATURES_DIR, "breeds.json")))
    num_classes = len(breeds)
    y = to_categorical(y_idx, num_classes=num_classes)
    return X, y, breeds

def build_classifier(input_shape, n_classes):
    model = Sequential([
        InputLayer(input_shape=input_shape),
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(n_classes, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    X, y, breeds = load_data()
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    print("Train/Val/Test shapes:", X_train.shape, X_val.shape, X_test.shape)
    model = build_classifier(X_train.shape[1:], y_train.shape[1])
    ckpt = os.path.join(MODELS_DIR, "classifier_best.h5")
    es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    mc = ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True, verbose=1)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=128, callbacks=[es, mc])
    # evaluate
    loss, acc = model.evaluate(X_test, y_test)
    print("Test accuracy:", acc, "loss:", loss)
    # save final model and labels
    model.save(os.path.join(MODELS_DIR, "classifier_final.h5"))
    json.dump(breeds, open(os.path.join(MODELS_DIR, "labels.json"), "w"))
    print("Saved final model and labels to", MODELS_DIR)

if __name__ == "__main__":
    main()
