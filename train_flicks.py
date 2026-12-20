
from pathlib import Path

import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "gesture_data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

CLASSES = [
    "LEFT",
    "RIGHT",
    "UP",
    "DOWN",
    "NEUTRAL",
    "RETURN",
    "OTHER"
]


def extract_features(sequence):

    velocity = np.diff(sequence, axis=0)

    acceleration = np.diff(
        velocity,
        axis=0
    )

    displacement = sequence[-1] - sequence[0]

    return np.concatenate([
        sequence.flatten(),
        velocity.flatten(),
        np.mean(sequence, axis=0),
        np.std(sequence, axis=0),
        np.min(sequence, axis=0),
        np.max(sequence, axis=0),
        np.mean(velocity, axis=0),
        np.std(velocity, axis=0),
        np.mean(np.abs(acceleration), axis=0),
        displacement
    ])


def load_dataset():

    X = []
    y = []

    print("\nSONARIX - Dataset de gestos\n")

    for label in CLASSES:

        files = sorted(
            (DATA_DIR / label).glob("*.npy")
        )

        valid = 0

        for file in files:

            sequence = np.load(
                file,
                allow_pickle=False
            )

            if sequence.shape != (30, 63):
                continue

            if not np.isfinite(sequence).all():
                continue

            features = extract_features(sequence)

            X.append(features)
            y.append(label)

            valid += 1

        print(f"{label}: {valid} amostras")

        if valid < 5:
            raise ValueError(
                f"Amostras insuficientes: {label}"
            )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y)
    )


def main():

    X, y = load_dataset()

    print(f"\nTotal: {len(X)} amostras")
    print(f"Caracteristicas: {X.shape[1]}")

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    print(f"Treinamento: {len(X_train)}")
    print(f"Teste: {len(X_test)}")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nTreinando modelo...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n=== RESULTADOS ===")

    print(f"\nAcuracia: {accuracy:.2%}\n")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Matriz de confusao:\n")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=CLASSES
        )
    )

    print("\nOrdem das classes:")

    print(CLASSES)

    model_path = (
        MODEL_DIR / "flick_classifier.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print("\nModelo salvo com sucesso!")

    print(model_path)


if __name__ == "__main__":
    main()
