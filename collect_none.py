
import csv
import cv2
import mediapipe as mp
import numpy as np
import time
import uuid

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
OUTPUT_DIR = BASE_DIR / "chord_data"
OUTPUT_PATH = OUTPUT_DIR / "none.csv"

TARGET = 500
CAPTURE_INTERVAL = 0.20
CAMERA_INDEX = 0

SESSION_ID = uuid.uuid4().hex[:12]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STAGES = [
    ("OPEN PALM", 75),
    ("CLOSED FIST", 75),
    ("EXTENDED FINGERS", 75),
    ("NAVIGATION GESTURES", 75),
    ("NATURAL HAND POSES", 100),
    ("RANDOM HAND POSES", 100)
]

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18),
    (18, 19), (19, 20)
]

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

def get_existing_count():
    if not OUTPUT_PATH.exists():
        return 0

    with OUTPUT_PATH.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        return sum(
            1 for row in reader
            if row.get("label") == "NONE"
        )

def get_stage(count):
    accumulated = 0

    for name, quantity in STAGES:
        if count < accumulated + quantity:
            return (
                name,
                count - accumulated,
                quantity
            )

        accumulated += quantity

    return "COMPLETE", TARGET, TARGET

def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]

    points = [
        (
            int(p.x * width),
            int(p.y * height)
        )
        for p in landmarks
    ]

    for start, end in CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 220, 120),
            2,
            cv2.LINE_AA
        )

    for point in points:
        cv2.circle(
            frame,
            point,
            4,
            (0, 255, 180),
            -1,
            cv2.LINE_AA
        )

def draw_interface(frame, count, recording, detected):
    height, width = frame.shape[:2]

    stage, stage_count, stage_target = get_stage(count)

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 180),
        (15, 15, 15),
        -1
    )

    cv2.rectangle(
        overlay,
        (0, height - 70),
        (width, height),
        (15, 15, 15),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.85,
        frame,
        0.15,
        0,
        frame
    )

    status = "RECORDING" if recording else "PAUSED"
    status_color = (
        (0, 220, 120)
        if recording
        else (0, 200, 255)
    )

    cv2.putText(
        frame,
        "SONARIX - NONE DATA COLLECTOR",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2
    )

    cv2.putText(
        frame,
        f"STAGE: {stage}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"STAGE: {stage_count}/{stage_target}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1
    )

    bar_x = 20
    bar_y = 150
    bar_width = width - 40
    bar_height = 15

    cv2.rectangle(
        frame,
        (bar_x, bar_y),
        (bar_x + bar_width, bar_y + bar_height),
        (70, 70, 70),
        -1
    )

    progress = min(count / TARGET, 1.0)

    cv2.rectangle(
        frame,
        (bar_x, bar_y),
        (
            bar_x + int(bar_width * progress),
            bar_y + bar_height
        ),
        (0, 220, 120),
        -1
    )

    hand_status = (
        "LEFT HAND DETECTED"
        if detected
        else "SHOW LEFT HAND"
    )

    cv2.putText(
        frame,
        hand_status,
        (20, height - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 220, 120) if detected else (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"TOTAL: {count}/{TARGET} | SPACE: Record/Pause | ESC: Exit",
        (20, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

def main():
    count = get_existing_count()

    if count >= TARGET:
        print(f"Dataset completo: {count} amostras.")
        return

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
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

    recording = False
    last_capture = 0.0
    last_timestamp = -1

    new_file = (
        not OUTPUT_PATH.exists()
        or OUTPUT_PATH.stat().st_size == 0
    )

    header = ["label", "source"]

    for i in range(21):
        header.extend([
            f"x{i}",
            f"y{i}",
            f"z{i}"
        ])

    print(f"Amostras existentes: {count}")
    print(f"Meta: {TARGET}")
    print("Use ESPACO para iniciar ou pausar.")
    print("Use ESC para sair.")

    try:
        with OUTPUT_PATH.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if new_file:
                writer.writerow(header)
                file.flush()

            with vision.HandLandmarker.create_from_options(
                options
            ) as detector:

                while True:
                    success, frame = cap.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)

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

                    selected = None
                    best_score = -1

                    for i, handedness in enumerate(
                        result.handedness
                    ):
                        if not handedness:
                            continue

                        category = handedness[0]

                        if category.category_name != "Right":
                            continue

                        if category.score > best_score:
                            selected = i
                            best_score = category.score

                    detected = selected is not None

                    if detected:
                        draw_hand(
                            frame,
                            result.hand_landmarks[selected]
                        )

                        now = time.monotonic()

                        if (
                            recording
                            and count < TARGET
                            and now - last_capture
                            >= CAPTURE_INTERVAL
                            and selected
                            < len(result.hand_world_landmarks)
                        ):
                            features = normalize_landmarks(
                                result.hand_world_landmarks[selected]
                            )

                            if features is not None:
                                old_stage = get_stage(count)[0]

                                writer.writerow(
                                    [
                                        "NONE",
                                        f"none_{SESSION_ID}_{count + 1}"
                                    ] + features
                                )

                                file.flush()

                                count += 1
                                last_capture = now

                                new_stage = get_stage(count)[0]

                                print(
                                    f"\rAmostras: {count}/{TARGET}",
                                    end="",
                                    flush=True
                                )

                                if old_stage != new_stage:
                                    recording = False

                                    print()
                                    print(
                                        f"Proxima etapa: {new_stage}"
                                    )

                    draw_interface(
                        frame,
                        count,
                        recording,
                        detected
                    )

                    cv2.imshow(
                        "Sonarix - NONE Collector",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == 27:
                        break

                    if key == 32 and count < TARGET:
                        recording = not recording

                    if count >= TARGET:
                        recording = False

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print()
    print("=" * 50)
    print(f"TOTAL COLETADO: {count}/{TARGET}")
    print(f"Arquivo: {OUTPUT_PATH}")
    print("=" * 50)

if __name__ == "__main__":
    main()
