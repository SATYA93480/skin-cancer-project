import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from src.models.model import build_model

def load_data():
    X_train = np.load("data/processed/X_train.npy")
    X_test = np.load("data/processed/X_test.npy")
    y_train = np.load("data/processed/y_train.npy")
    y_test = np.load("data/processed/y_test.npy")

    return X_train, X_test, y_train, y_test


def train_model():
    print("[INFO] Loading processed data...")
    X_train, X_test, y_train, y_test = load_data()

    print("[INFO] Calculating class weights...")
    classes = np.unique(y_train)

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )

    class_weights = dict(enumerate(class_weights))
    print("[INFO] Class Weights:", class_weights)

    print("[INFO] Building model...")
    model = build_model()

    print("[INFO] Training started...")
    model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=32,
        validation_data=(X_test, y_test),
        class_weight=class_weights
    )

    print("[INFO] Saving model...")
    model.save("saved_models/model.h5")

    print("[INFO] Training complete!")