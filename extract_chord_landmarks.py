
import csv
import cv2
import mediapipe as mp
import numpy as np
import time

from pathlib import Path
from collections import Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
OUTPUT_DIR = BASE_DIR / "chord_data"

CLASSES = ["A", "B", "C", "D", "E", "F", "G"]
SPLITS = ["train", "valid", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PADDING = 0.40
CONFIDENCE = 0.30

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE
)

def normalize_landmarks(landmarks):
    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32
    )

    points -= points[0].copy()

    scale = np.max(
        np.linalg.norm(points, axis=1)
    )

    if scale < 1e-6:
        return None

    points /= scale

    return points.flatten().tolist()

def read_annotations(path):
    annotations = []

    if not path.exists():
        return annotations

    for line in path.read_text().splitlines():
        values = line.strip().split()

        if len(values) != 5:
            continue

        try:
            class_id = int(values[0])
            cx, cy, w, h = map(float, values[1:])
        except ValueError:
            continue

        if 0 <= class_id < len(CLASSES) and w > 0 and h > 0:
            annotations.append((class_id, cx, cy, w, h))

    return annotations

def crop_annotation(image, annotation):
    _, cx, cy, bw, bh = annotation

    height, width = image.shape[:2]

    cx *= width
    cy *= height
    bw *= width
    bh *= height

    size = max(bw, bh) * (1 + 2 * PADDING)

    x1 = max(0, int(cx - size / 2))
    y1 = max(0, int(cy - size / 2))
    x2 = min(width, int(cx + size / 2))
    y2 = min(height, int(cy + size / 2))

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2], x1, y1

def extract_hand(detector, image, annotation):
    cropped = crop_annotation(image, annotation)

    if cropped is None:
        return None

    crop, offset_x, offset_y = cropped

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb)
    )

    result = detector.detect(mp_image)

    if not result.hand_landmarks:
        return None

    height, width = image.shape[:2]
    crop_h, crop_w = crop.shape[:2]

    _, cx, cy, bw, bh = annotation

    target = np.array(
        [cx * width, cy * height]
    )

    box_min = np.array([
        (cx - bw / 2) * width,
        (cy - bh / 2) * height
    ])

    box_max = np.array([
        (cx + bw / 2) * width,
        (cy + bh / 2) * height
    ])

    best_index = None
    best_distance = float("inf")

    for i, landmarks in enumerate(result.hand_landmarks):
        points = np.array([
            [
                offset_x + p.x * crop_w,
                offset_y + p.y * crop_h
            ]
            for p in landmarks
        ])

        center = points.mean(axis=0)

        inside = np.mean(
            np.all(
                (points >= box_min) &
                (points <= box_max),
                axis=1
            )
        )

        if inside < 0.40:
            continue

        distance = np.linalg.norm(center - target)

        if distance < best_distance:
            best_distance = distance
            best_index = i

    if best_index is None:
        return None

    if best_index >= len(result.hand_world_landmarks):
        return None

    return normalize_landmarks(
        result.hand_world_landmarks[best_index]
    )

def process_split(detector, split):
    images_dir = DATASET_DIR / split / "images"
    labels_dir = DATASET_DIR / split / "labels"

    if not images_dir.exists():
        print(f"Pasta inexistente: {images_dir}")
        return Counter()

    images = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    output_path = OUTPUT_DIR / f"{split}.csv"

    counts = Counter()
    failed = Counter()
    skipped = 0

    start = time.time()

    print()
    print("=" * 60)
    print(f"Conjunto: {split}")
    print(f"Imagens encontradas: {len(images)}")
    print("=" * 60)

    header = ["label", "source"]

    for i in range(21):
        header.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)
        writer.writerow(header)

        for index, image_path in enumerate(images, 1):
            image = cv2.imread(str(image_path))

            if image is None:
                skipped += 1
                continue

            label_path = labels_dir / (
                image_path.stem + ".txt"
            )

            annotations = read_annotations(label_path)

            if not annotations:
                skipped += 1

            for annotation_index, annotation in enumerate(annotations):
                class_id = annotation[0]
                chord = CLASSES[class_id]

                features = extract_hand(
                    detector,
                    image,
                    annotation
                )

                if features is None:
                    failed[chord] += 1
                    continue

                source = f"{image_path.name}:{annotation_index}"

                writer.writerow(
                    [chord, source] + features
                )

                counts[chord] += 1

            if index % 25 == 0 or index == len(images):
                file.flush()

                elapsed = time.time() - start

                print(
                    f"\r{index}/{len(images)} imagens | "
                    f"Extraidas: {sum(counts.values())} | "
                    f"Falhas: {sum(failed.values())} | "
                    f"Tempo: {elapsed:.1f}s",
                    end="",
                    flush=True
                )

    print()
    print()

    for chord in CLASSES:
        print(
            f"{chord}: {counts[chord]} validas | "
            f"{failed[chord]} falhas"
        )

    print(f"Imagens ignoradas: {skipped}")
    print(f"Total extraido: {sum(counts.values())}")
    print(f"Arquivo: {output_path}")

    return counts

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(DATASET_DIR)

    total = Counter()

    with vision.HandLandmarker.create_from_options(
        options
    ) as detector:

        for split in SPLITS:
            total.update(
                process_split(detector, split)
            )

    print()
    print("=" * 60)
    print("EXTRACAO FINALIZADA")
    print("=" * 60)

    for chord in CLASSES:
        print(f"{chord}: {total[chord]} amostras")

    print("-" * 60)
    print(f"TOTAL: {sum(total.values())} amostras")
    print(f"Destino: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
