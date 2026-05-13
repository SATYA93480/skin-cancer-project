from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from src.data.load_processed import load_processed_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "saved_models" / "model.h5"


def load_trained_model(model_path: Path = MODEL_PATH):
    """Load a trained Keras model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    print(f"[INFO] Loading trained model from: {model_path}")
    return load_model(model_path)


def evaluate_model(model_path: Path = MODEL_PATH):
    """Load the trained model and processed test data, then print evaluation metrics."""
    model = load_trained_model(model_path)

    print("[INFO] Loading processed test data...")
    _, X_test, _, y_test = load_processed_data()

    print("[INFO] Running predictions on test data...")
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.65).astype(np.int32)

    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)

    print(f"[RESULT] Accuracy: {accuracy:.4f}")
    print("[RESULT] Confusion Matrix:")
    print(conf_matrix)
    print("[RESULT] Classification Report:")
    print(class_report)

    return accuracy, conf_matrix, class_report


if __name__ == "__main__":
    evaluate_model()
