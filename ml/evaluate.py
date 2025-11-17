# ml/evaluate.py

import json
import joblib
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .config import config


def evaluate():
    # Load model
    model = joblib.load(config.model_path)

    # Load dataset dan split
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=data.target,
    )

    # Predict
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Store metrics
    metrics = {
        "accuracy": acc,
        "n_estimators": config.n_estimators,
    }

    with open(config.metrics_path, "w") as f:
        json.dump(metrics, f)

    print(f"Re-evaluated metrics: {metrics}")

    # Optional gating — untuk CI/CD atau fail fast pipeline
    if acc < 0.9:
        raise ValueError(f"Accuracy too low: {acc:.3f}")


if __name__ == "__main__":
    evaluate()
