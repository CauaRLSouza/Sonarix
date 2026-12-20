
import csv
import re
import json
import time
import joblib
import numpy as np

from pathlib import Path
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "chord_data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "chord_reports"

MODEL_PATH = MODEL_DIR / "chord_classifier.joblib"

CLASSES = ["A", "B", "C", "D", "E", "F", "G", "NONE"]
CHORDS = CLASSES[:-1]

SEED = 42
MAX_EPOCHS = 300
PATIENCE = 30
MIN_DELTA = 0.0001

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def normalize_geometry(features):
    points = np.asarray(
        features,
        dtype=np.float64
    ).reshape(21, 3)

    points = points - points[0].copy()

    axis_y = points[9].copy()
    norm_y = np.linalg.norm(axis_y)

    if norm_y < 1e-8:
        return None

    axis_y /= norm_y

    axis_x = points[5] - points[17]

    axis_x -= np.dot(
        axis_x,
        axis_y
    ) * axis_y

    norm_x = np.linalg.norm(axis_x)

    if norm_x < 1e-8:
        return None

    axis_x /= norm_x

    axis_z = np.cross(axis_x, axis_y)

    norm_z = np.linalg.norm(axis_z)

    if norm_z < 1e-8:
        return None

    axis_z /= norm_z

    basis = np.column_stack([
        axis_x,
        axis_y,
        axis_z
    ])

    points = points @ basis

    scale = np.max(
        np.linalg.norm(points, axis=1)
    )

    if scale < 1e-8:
        return None

    points /= scale

    return points.flatten().astype(np.float32)

def mirror_features(features):
    points = features.reshape(21, 3).copy()
    points[:, 2] *= -1

    return points.flatten()

def get_source_group(source, label):
    if label == "NONE":
        parts = source.split("_")

        if len(parts) >= 3:
            return "_".join(parts[:2])

        return source

    source = source.split(":")[0]
    source = Path(source).stem

    source = re.split(
        r"\.rf\.",
        source,
        flags=re.IGNORECASE
    )[0]

    source = re.split(
        r"[_-]Augmented",
        source,
        flags=re.IGNORECASE
    )[0]

    source = re.sub(
        r"[_-](jpg|jpeg|png|webp|bmp)$",
        "",
        source,
        flags=re.IGNORECASE
    )

    return f"{label}:{source.lower()}"

def load_dataset():
    samples = []

    for filename in [
        "train.csv",
        "valid.csv",
        "test.csv",
        "none.csv"
    ]:

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                label = row["label"].strip().upper()

                if label not in CLASSES:
                    continue

                features = []

                for i in range(21):
                    features.extend([
                        float(row[f"x{i}"]),
                        float(row[f"y{i}"]),
                        float(row[f"z{i}"])
                    ])

                if not np.isfinite(features).all():
                    continue

                normalized = normalize_geometry(features)

                if normalized is None:
                    continue

                samples.append({
                    "label": label,
                    "source": row["source"],
                    "group": get_source_group(
                        row["source"],
                        label
                    ),
                    "features": normalized
                })

    return samples

def split_dataset(samples):
    rng = np.random.default_rng(SEED)

    train = []
    valid = []
    test = []

    for label in CHORDS:
        subset = [
            sample for sample in samples
            if sample["label"] == label
        ]

        groups = sorted({
            sample["group"]
            for sample in subset
        })

        if len(groups) < 3:
            raise ValueError(
                f"Grupos insuficientes para {label}"
            )

        rng.shuffle(groups)

        n_test = max(
            1,
            round(len(groups) * 0.15)
        )

        n_valid = max(
            1,
            round(len(groups) * 0.15)
        )

        test_groups = set(groups[:n_test])

        valid_groups = set(
            groups[n_test:n_test + n_valid]
        )

        train_groups = set(
            groups[n_test + n_valid:]
        )

        for sample in subset:
            group = sample["group"]

            if group in test_groups:
                test.append(sample)

            elif group in valid_groups:
                valid.append(sample)

            elif group in train_groups:
                train.append(sample)

    none_samples = [
        sample for sample in samples
        if sample["label"] == "NONE"
    ]

    train.extend(none_samples)

    return train, valid, test

def make_arrays(samples, augment=False):
    x = []
    y = []

    for sample in samples:
        features = sample["features"]
        label = sample["label"]

        x.append(features)
        y.append(label)

        if augment:
            x.append(
                mirror_features(features)
            )

            y.append(label)

    return (
        np.asarray(x, dtype=np.float32),
        np.asarray(y)
    )

def print_distribution(name, samples):
    counts = Counter(
        sample["label"]
        for sample in samples
    )

    print()
    print(name)
    print("-" * 50)

    for label in CLASSES:
        print(f"{label:>5}: {counts[label]}")

    print(f"TOTAL: {len(samples)}")

def predict_probabilities(
    model,
    scaler,
    features
):
    mirrored = np.asarray([
        mirror_features(row)
        for row in features
    ])

    original_probabilities = model.predict_proba(
        scaler.transform(features)
    )

    mirrored_probabilities = model.predict_proba(
        scaler.transform(mirrored)
    )

    return (
        original_probabilities
        + mirrored_probabilities
    ) / 2

def main():
    start = time.time()

    print("=" * 60)
    print("SONARIX - CHORD CLASSIFIER TRAINING")
    print("=" * 60)

    samples = load_dataset()

    print(f"Amostras carregadas: {len(samples)}")

    train, valid, test = split_dataset(samples)

    print_distribution("TREINAMENTO", train)
    print_distribution("VALIDACAO", valid)
    print_distribution("TESTE", test)

    train_groups = {
        sample["group"]
        for sample in train
    }

    valid_groups = {
        sample["group"]
        for sample in valid
    }

    test_groups = {
        sample["group"]
        for sample in test
    }

    if (
        train_groups & valid_groups
        or train_groups & test_groups
        or valid_groups & test_groups
    ):
        raise RuntimeError(
            "Vazamento entre grupos detectado."
        )

    print()
    print("Grupos separados corretamente.")
    print("NONE utilizada somente no treinamento.")

    x_train, y_train = make_arrays(
        train,
        augment=True
    )

    x_valid, y_valid = make_arrays(valid)
    x_test, y_test = make_arrays(test)

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(
        x_train
    )

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=1,
        shuffle=True,
        random_state=SEED
    )

    best_score = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_model = None

    history = []
    stale_epochs = 0

    print()
    print("=" * 60)
    print("INICIANDO TREINAMENTO")
    print("=" * 60)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.partial_fit(
            x_train_scaled,
            y_train,
            classes=np.asarray(CLASSES)
        )

        probabilities = predict_probabilities(
            model,
            scaler,
            x_valid
        )

        predictions = model.classes_[
            np.argmax(probabilities, axis=1)
        ]

        train_accuracy = model.score(
            x_train_scaled,
            y_train
        )

        valid_accuracy = accuracy_score(
            y_valid,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_valid,
            predictions
        )

        valid_loss = log_loss(
            y_valid,
            probabilities,
            labels=model.classes_
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(model.loss_),
            "train_accuracy": float(train_accuracy),
            "valid_loss": float(valid_loss),
            "valid_accuracy": float(valid_accuracy),
            "balanced_accuracy": float(
                balanced_accuracy
            )
        })

        improved = (
            balanced_accuracy > best_score + MIN_DELTA
            or (
                abs(
                    balanced_accuracy - best_score
                ) <= MIN_DELTA
                and valid_loss < best_loss - MIN_DELTA
            )
        )

        if improved:
            best_score = balanced_accuracy
            best_loss = valid_loss
            best_epoch = epoch

            best_model = {
                "coefs": [
                    value.copy()
                    for value in model.coefs_
                ],
                "intercepts": [
                    value.copy()
                    for value in model.intercepts_
                ]
            }

            stale_epochs = 0

        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"Loss: {model.loss_:.4f} | "
            f"Train: {train_accuracy * 100:6.2f}% | "
            f"Val: {valid_accuracy * 100:6.2f}% | "
            f"Balanced: {balanced_accuracy * 100:6.2f}%"
            + (" | BEST" if improved else "")
        )

        if stale_epochs >= PATIENCE:
            print()
            print(
                f"Early stopping na epoca {epoch}"
            )

            break

    if best_model is None:
        raise RuntimeError(
            "Nenhum modelo valido foi encontrado."
        )

    model.coefs_ = best_model["coefs"]
    model.intercepts_ = best_model["intercepts"]

    probabilities = predict_probabilities(
        model,
        scaler,
        x_test
    )

    predictions = model.classes_[
        np.argmax(probabilities, axis=1)
    ]

    test_accuracy = accuracy_score(
        y_test,
        predictions
    )

    test_balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    print()
    print("=" * 60)
    print("RESULTADO FINAL")
    print("=" * 60)

    print(f"Melhor epoca: {best_epoch}")

    print(
        f"Validacao balanceada: "
        f"{best_score * 100:.2f}%"
    )

    print(
        f"Acuracia de teste: "
        f"{test_accuracy * 100:.2f}%"
    )

    print(
        f"Acuracia balanceada de teste: "
        f"{test_balanced_accuracy * 100:.2f}%"
    )

    print()
    print(report)

    print("MATRIZ DE CONFUSAO")
    print(
        "     "
        + " ".join(
            f"{label:>5}"
            for label in CLASSES
        )
    )

    for label, row in zip(CLASSES, matrix):
        print(
            f"{label:>5}"
            + " ".join(
                f"{value:>5}"
                for value in row
            )
        )

    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", model)
    ])

    artifact = {
        "model": pipeline,
        "classes": list(model.classes_),
        "feature_count": 63,
        "normalization": "palm_basis_v1",
        "mirror_axis": 2,
        "mirror_ensemble": True,
        "best_epoch": best_epoch,
        "validation_balanced_accuracy": best_score,
        "test_accuracy": test_accuracy,
        "test_balanced_accuracy": test_balanced_accuracy,
        "none_independently_evaluated": False
    }

    joblib.dump(
        artifact,
        MODEL_PATH
    )

    with (
        REPORT_DIR / "training_history.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4
        )

    with (
        REPORT_DIR / "classification_report.txt"
    ).open("w", encoding="utf-8") as file:

        file.write(report)

    with (
        REPORT_DIR / "confusion_matrix.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["actual/predicted"] + CLASSES
        )

        for label, row in zip(CLASSES, matrix):
            writer.writerow(
                [label] + row.tolist()
            )

    with (
        REPORT_DIR / "dataset_split.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "split",
            "label",
            "source",
            "group"
        ])

        for name, subset in [
            ("train", train),
            ("valid", valid),
            ("test", test)
        ]:

            for sample in subset:
                writer.writerow([
                    name,
                    sample["label"],
                    sample["source"],
                    sample["group"]
                ])

    elapsed = time.time() - start

    print()
    print("=" * 60)
    print("TREINAMENTO FINALIZADO")
    print("=" * 60)

    print(f"Tempo: {elapsed:.2f}s")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Relatorios: {REPORT_DIR}")
    print("NONE ainda exige avaliacao independente.")

if __name__ == "__main__":
    main()
