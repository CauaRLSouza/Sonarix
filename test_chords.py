
import cv2
import joblib
import mediapipe as mp
import numpy as np
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from train_chords import normalize_geometry, mirror_features

BASE_DIR = Path(__file__).resolve().parent
HAND_MODEL = BASE_DIR / "models" / "hand_landmarker.task"
CHORD_MODEL = BASE_DIR / "models" / "chord_classifier.joblib"

CAMERA_INDEX = 0
CONFIDENCE = 0.80

CLASSES = ["A", "B", "C", "D", "E", "F", "G", "NONE"]

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18),
    (18, 19), (19, 20)
]

def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]

    points = [
        (int(p.x * width), int(p.y * height))
        for p in landmarks
    ]

    for start, end in CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 150, 40),
            2,
            cv2.LINE_AA
        )

    for point in points:
        cv2.circle(
            frame,
            point,
            4,
            (255, 200, 80),
            -1,
            cv2.LINE_AA
        )

def predict_chord(model, classes, landmarks):
    features = np.array([
        [p.x, p.y, p.z]
        for p in landmarks
    ], dtype=np.float32)

    features = normalize_geometry(features)

    if features is None:
        return None

    mirrored = mirror_features(features)

    inputs = np.stack([
        features,
        mirrored
    ])

    probabilities = model.predict_proba(inputs)
    probabilities = probabilities.mean(axis=0)

    return {
        str(label): float(probability)
        for label, probability in zip(
            classes,
            probabilities
        )
    }

def draw_panel(
    frame,
    probabilities,
    confidence,
    detected,
    fps,
    selected_hand
):
    height, width = frame.shape[:2]

    panel_width = 310

    panel = np.zeros(
        (height, panel_width, 3),
        dtype=np.uint8
    )

    panel[:] = (22, 22, 27)

    cv2.putText(
        panel,
        "SONARIX",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        "MLP CHORD TEST",
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (170, 170, 170),
        1
    )

    prediction = "NO HAND"
    raw_prediction = "-"
    score = 0.0

    color = (100, 100, 100)

    if detected and probabilities:
        raw_prediction = max(
            probabilities,
            key=probabilities.get
        )

        score = probabilities[raw_prediction]

        if raw_prediction == "NONE":
            prediction = "NONE"
            color = (0, 200, 255)

        elif score >= confidence:
            prediction = raw_prediction
            color = (0, 220, 120)

        else:
            prediction = "UNCERTAIN"
            color = (0, 165, 255)

    cv2.putText(
        panel,
        prediction,
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        color,
        2
    )

    cv2.putText(
        panel,
        f"Raw: {raw_prediction} ({score * 100:.1f}%)",
        (20, 137),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 210, 210),
        1
    )

    cv2.putText(
        panel,
        f"Threshold: {confidence * 100:.0f}%",
        (20, 164),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.line(
        panel,
        (20, 180),
        (290, 180),
        (65, 65, 65),
        1
    )

    available_height = height - 280

    row_height = min(
        46,
        max(23, available_height // 8)
    )

    start_y = 205

    for i, label in enumerate(CLASSES):
        probability = probabilities.get(
            label,
            0.0
        )

        y = start_y + i * row_height

        bar_x = 75
        bar_width = 145
        bar_height = 12

        bar_color = (110, 110, 110)

        if label == raw_prediction:
            if label == "NONE":
                bar_color = (0, 200, 255)

            elif probability >= confidence:
                bar_color = (0, 220, 120)

            else:
                bar_color = (0, 165, 255)

        cv2.putText(
            panel,
            label,
            (20, y + 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 230, 230),
            1
        )

        cv2.rectangle(
            panel,
            (bar_x, y),
            (bar_x + bar_width, y + bar_height),
            (55, 55, 60),
            -1
        )

        cv2.rectangle(
            panel,
            (bar_x, y),
            (
                bar_x + int(bar_width * probability),
                y + bar_height
            ),
            bar_color,
            -1
        )

        cv2.putText(
            panel,
            f"{probability * 100:5.1f}%",
            (230, y + 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (230, 230, 230),
            1
        )

    cv2.putText(
        panel,
        f"Hand: {selected_hand}",
        (20, height - 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1
    )

    cv2.putText(
        panel,
        f"FPS: {fps:.1f}",
        (20, height - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 180, 180),
        1
    )

    cv2.putText(
        panel,
        "+/-: Threshold | H: Hand | ESC: Exit",
        (10, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (180, 180, 180),
        1
    )

    return np.hstack([
        frame,
        panel
    ])

def main():
    confidence = CONFIDENCE

    if not CHORD_MODEL.exists():
        raise FileNotFoundError(CHORD_MODEL)

    if not HAND_MODEL.exists():
        raise FileNotFoundError(HAND_MODEL)

    artifact = joblib.load(CHORD_MODEL)

    model = artifact["model"]
    classes = artifact["classes"]

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Nao foi possivel abrir a camera.")
        return

    last_timestamp = -1
    last_time = time.monotonic()

    fps = 0.0

    hand_modes = [
        "LEFT",
        "RIGHT",
        "BOTH"
    ]

    hand_mode_index = 0

    print("=" * 50)
    print("SONARIX - MLP CHORD TEST")
    print("=" * 50)
    print(f"Modelo: {CHORD_MODEL}")
    print(f"Classes: {classes}")
    print("+/-: Ajustar confianca")
    print("H: Alternar mao")
    print("ESC: Sair")

    try:
        with vision.HandLandmarker.create_from_options(
            options
        ) as detector:

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                if frame.shape[0] < 480:
                    scale = 480 / frame.shape[0]

                    frame = cv2.resize(
                        frame,
                        None,
                        fx=scale,
                        fy=scale
                    )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb)
                )

                timestamp = max(
                    last_timestamp + 1,
                    int(time.monotonic() * 1000)
                )

                last_timestamp = timestamp

                result = detector.detect_for_video(
                    mp_image,
                    timestamp
                )

                probabilities = {}
                detected = False
                selected_hand = "-"
                best_score = -1

                mode = hand_modes[
                    hand_mode_index
                ]

                for i, handedness in enumerate(
                    result.handedness
                ):
                    if not handedness:
                        continue

                    category = handedness[0]

                    anatomical_hand = (
                        "LEFT"
                        if category.category_name == "Right"
                        else "RIGHT"
                    )

                    if (
                        mode != "BOTH"
                        and anatomical_hand != mode
                    ):
                        continue

                    if i >= len(
                        result.hand_world_landmarks
                    ):
                        continue

                    if category.score > best_score:
                        best_score = category.score

                        probabilities = predict_chord(
                            model,
                            classes,
                            result.hand_world_landmarks[i]
                        )

                        if probabilities is None:
                            probabilities = {}
                            continue

                        detected = True
                        selected_hand = anatomical_hand

                        selected_landmarks = (
                            result.hand_landmarks[i]
                        )

                if detected:
                    draw_hand(
                        frame,
                        selected_landmarks
                    )

                now = time.monotonic()

                delta = now - last_time
                last_time = now

                if delta > 0:
                    current_fps = 1 / delta

                    fps = (
                        current_fps
                        if fps == 0
                        else fps * 0.9 + current_fps * 0.1
                    )

                cv2.putText(
                    frame,
                    f"MODE: {mode}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2
                )

                display = draw_panel(
                    frame,
                    probabilities,
                    confidence,
                    detected,
                    fps,
                    selected_hand
                )

                cv2.imshow(
                    "Sonarix - Chord Classifier Test",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key == 27:
                    break

                if key in (ord("+"), ord("=")):
                    confidence = min(
                        0.99,
                        round(confidence + 0.05, 2)
                    )

                if key in (ord("-"), ord("_")):
                    confidence = max(
                        0.05,
                        round(confidence - 0.05, 2)
                    )

                if key in (ord("h"), ord("H")):
                    hand_mode_index = (
                        hand_mode_index + 1
                    ) % len(hand_modes)

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
