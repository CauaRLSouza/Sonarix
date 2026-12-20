
import cv2
import mediapipe as mp
import numpy as np
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "gesture_data"

DATA_DIR.mkdir(exist_ok=True)

CLASSES = [
    "LEFT",
    "RIGHT",
    "UP",
    "DOWN",
    "NEUTRAL",
    "RETURN",
    "OTHER"
]

LABELS = {
    "LEFT": "ESQUERDA",
    "RIGHT": "DIREITA",
    "UP": "CIMA",
    "DOWN": "BAIXO",
    "NEUTRAL": "NEUTRO",
    "RETURN": "RETORNO",
    "OTHER": "OUTROS"
}

TARGET = 30
SEQUENCE_LENGTH = 30
RECORD_DURATION = 1.5
PREPARE_DURATION = 1.5

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "models" / "hand_landmarker.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(
    options
)

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

counts = {}

for label in CLASSES:

    folder = DATA_DIR / label

    folder.mkdir(exist_ok=True)

    counts[label] = len(
        list(folder.glob("*.npy"))
    )

current_class = 0
state = "IDLE"

state_start = 0
last_timestamp = -1

samples = []
sample_times = []

message = "Pressione ESPACO para iniciar"


def normalize_hand(hand):

    points = np.array(
        [
            [point.x, point.y, point.z]
            for point in hand
        ],
        dtype=np.float32
    )

    points[:, 0] *= -1
    points[:, 1] *= 480 / 640

    points -= points[0].copy()

    scale = np.linalg.norm(points[9])

    if scale < 0.0001:
        return None

    points /= scale

    return points.flatten()


def resample_sequence(sequence, timestamps):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    timestamps = np.asarray(
        timestamps,
        dtype=np.float64
    )

    new_times = np.linspace(
        timestamps[0],
        timestamps[-1],
        SEQUENCE_LENGTH
    )

    output = np.zeros(
        (SEQUENCE_LENGTH, 63),
        dtype=np.float32
    )

    for column in range(63):

        output[:, column] = np.interp(
            new_times,
            timestamps,
            sequence[:, column]
        )

    return output


def save_sequence(label, sequence, timestamps):

    processed = resample_sequence(
        sequence,
        timestamps
    )

    filename = (
        DATA_DIR
        / label
        / f"{time.time_ns()}.npy"
    )

    np.save(filename, processed)

    counts[label] += 1

    print(
        f"{label}: {counts[label]}/{TARGET}"
    )


def draw_text(
    frame,
    text,
    position,
    scale=0.6,
    color=(255, 255, 255),
    thickness=1
):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


try:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        now = time.monotonic()

        frame = cv2.resize(
            frame,
            (640, 480)
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )

        last_timestamp = timestamp

        result = detector.detect_for_video(
            image,
            timestamp
        )

        display = cv2.flip(frame, 1)

        hand = None
        features = None

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            features = normalize_hand(hand)

            for point in hand:

                x = 639 - int(point.x * 640)
                y = int(point.y * 480)

                cv2.circle(
                    display,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

        label = CLASSES[current_class]

        if state == "PREPARE":

            elapsed = now - state_start

            remaining = max(
                0,
                PREPARE_DURATION - elapsed
            )

            message = (
                f"Prepare-se: {remaining:.1f}"
            )

            if elapsed >= PREPARE_DURATION:

                state = "RECORDING"
                state_start = now

                samples = []
                sample_times = []

        elif state == "RECORDING":

            elapsed = now - state_start

            if features is not None:

                samples.append(features)

                sample_times.append(elapsed)

            remaining = max(
                0,
                RECORD_DURATION - elapsed
            )

            message = (
                f"GRAVANDO: {remaining:.1f}s"
            )

            if elapsed >= RECORD_DURATION:

                valid = (
                    len(samples) >= 8
                    and sample_times[0] <= 0.25
                    and sample_times[-1] >= 1.25
                    and max(
                        np.diff(sample_times)
                    ) <= 0.35
                )

                if valid:

                    save_sequence(
                        label,
                        samples,
                        sample_times
                    )

                    message = "Amostra salva!"

                else:

                    message = (
                        "Rastreamento insuficiente. Repita."
                    )

                state = "IDLE"

        cv2.rectangle(
            display,
            (0, 0),
            (640, 115),
            (20, 20, 20),
            -1
        )

        draw_text(
            display,
            "SONARIX - Coleta de gestos",
            (15, 28),
            0.75,
            thickness=2
        )

        draw_text(
            display,
            f"Gesto: {LABELS[label]}",
            (15, 60),
            0.7,
            (0, 255, 255),
            2
        )

        draw_text(
            display,
            f"Amostras: {counts[label]}/{TARGET}",
            (15, 90),
            0.6,
            (0, 255, 0),
            2
        )

        progress = min(
            counts[label] / TARGET,
            1.0
        )

        cv2.rectangle(
            display,
            (15, 100),
            (625, 107),
            (70, 70, 70),
            -1
        )

        cv2.rectangle(
            display,
            (15, 100),
            (15 + int(610 * progress), 107),
            (0, 200, 0),
            -1
        )

        cv2.rectangle(
            display,
            (0, 365),
            (640, 480),
            (20, 20, 20),
            -1
        )

        color = (
            (0, 0, 255)
            if state == "RECORDING"
            else (0, 255, 255)
        )

        draw_text(
            display,
            message,
            (15, 392),
            0.6,
            color,
            2
        )

        total = sum(counts.values())

        draw_text(
            display,
            f"Total: {total}/{TARGET * len(CLASSES)}",
            (15, 420),
            0.55
        )

        draw_text(
            display,
            "ESPACO: Gravar | A/D: Trocar gesto",
            (15, 445),
            0.5
        )

        draw_text(
            display,
            "X: Excluir ultima amostra | Q: Sair",
            (15, 468),
            0.5
        )

        if state == "RECORDING":

            cv2.circle(
                display,
                (610, 135),
                8,
                (0, 0, 255),
                -1
            )

        cv2.imshow(
            "Sonarix - Coleta",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

        if state == "IDLE":

            if key == 32:

                state = "PREPARE"
                state_start = time.monotonic()

            elif key == ord("d"):

                current_class = (
                    current_class + 1
                ) % len(CLASSES)

                message = "Pressione ESPACO para iniciar"

            elif key == ord("a"):

                current_class = (
                    current_class - 1
                ) % len(CLASSES)

                message = "Pressione ESPACO para iniciar"

            elif key == ord("x"):

                files = sorted(
                    (DATA_DIR / label).glob("*.npy")
                )

                if files:

                    files[-1].unlink()

                    counts[label] = len(files) - 1

                    message = "Ultima amostra excluida"

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
