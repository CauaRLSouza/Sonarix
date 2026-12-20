
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time

from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from train_flicks import extract_features


BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models" / "flick_classifier.joblib"
)

SEQUENCE_LENGTH = 30
WINDOW_DURATION = 1.5
PREDICTION_INTERVAL = 0.08
CONFIDENCE_THRESHOLD = 0.65
NEUTRAL_THRESHOLD = 0.55
NEUTRAL_HOLD = 0.25

DIRECTIONS = {
    "LEFT": "ESQUERDA",
    "RIGHT": "DIREITA",
    "UP": "CIMA",
    "DOWN": "BAIXO"
}

LABELS = {
    **DIRECTIONS,
    "NEUTRAL": "NEUTRO",
    "RETURN": "RETORNO",
    "OTHER": "OUTROS"
}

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

buffer = deque()

last_timestamp = -1
last_prediction = 0
last_seen = None

prediction = "OTHER"
confidence = 0.0

state = "WAIT_NEUTRAL"
neutral_since = None

last_action = ""
action_time = 0

candidate = None
candidate_count = 0

playing = False

counts = {
    direction: 0
    for direction in DIRECTIONS
}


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


def resample_buffer(samples):

    timestamps = np.asarray(
        [sample[0] for sample in samples],
        dtype=np.float64
    )

    sequence = np.asarray(
        [sample[1] for sample in samples],
        dtype=np.float32
    )

    new_times = np.linspace(
        timestamps[-1] - WINDOW_DURATION,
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


def predict_gesture(samples):

    sequence = resample_buffer(samples)

    features = extract_features(
        sequence
    ).reshape(1, -1)

    probabilities = model.predict_proba(
        features
    )[0]

    index = np.argmax(probabilities)

    return (
        str(model.classes_[index]),
        float(probabilities[index])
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

        frame = cv2.resize(
            frame,
            (640, 480)
        )

        now = time.monotonic()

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

        if features is not None and not playing:

            if (
                last_seen is not None
                and now - last_seen > 0.35
            ):

                buffer.clear()
                state = "WAIT_NEUTRAL"
                neutral_since = None
                candidate = None
                candidate_count = 0

            last_seen = now

            buffer.append(
                (now, features)
            )

            cutoff = now - WINDOW_DURATION

            while (
                len(buffer) > 2
                and buffer[1][0] <= cutoff
            ):

                buffer.popleft()

            duration = (
                buffer[-1][0] - buffer[0][0]
            )

            if (
                duration >= WINDOW_DURATION
                and len(buffer) >= 8
                and now - last_prediction
                >= PREDICTION_INTERVAL
            ):

                last_prediction = now

                prediction, confidence = (
                    predict_gesture(buffer)
                )

                if (
                    prediction == "NEUTRAL"
                    and confidence >= NEUTRAL_THRESHOLD
                ):

                    if neutral_since is None:
                        neutral_since = now

                    if (
                        now - neutral_since
                        >= NEUTRAL_HOLD
                    ):

                        state = "READY"

                    candidate = None
                    candidate_count = 0

                else:

                    neutral_since = None

                    if (
                        state == "READY"
                        and prediction in DIRECTIONS
                        and confidence >= CONFIDENCE_THRESHOLD
                    ):

                        if candidate == prediction:

                            candidate_count += 1

                        else:

                            candidate = prediction
                            candidate_count = 1

                        if candidate_count >= 2:

                            last_action = (
                                DIRECTIONS[prediction]
                            )

                            action_time = now

                            counts[prediction] += 1

                            state = "LOCKED"

                            candidate = None
                            candidate_count = 0

                            print(
                                f"FLICK: {last_action} | "
                                f"Confianca: {confidence:.1%}"
                            )

                    else:

                        candidate = None
                        candidate_count = 0

        else:

            if (
                playing
                or last_seen is None
                or now - last_seen > 0.35
            ):

                buffer.clear()

                state = "WAIT_NEUTRAL"

                neutral_since = None

                candidate = None
                candidate_count = 0

                prediction = "OTHER"
                confidence = 0.0

                last_seen = None

        cv2.rectangle(
            display,
            (0, 0),
            (640, 115),
            (20, 20, 20),
            -1
        )

        draw_text(
            display,
            "SONARIX - Flick Classifier",
            (15, 28),
            0.75,
            thickness=2
        )

        status = (
            "GESTOS BLOQUEADOS"
            if playing
            else state
        )

        status_color = (
            (0, 255, 0)
            if state == "READY" and not playing
            else (0, 255, 255)
        )

        draw_text(
            display,
            f"Estado: {status}",
            (15, 57),
            0.65,
            status_color,
            2
        )

        draw_text(
            display,
            f"Previsao: {LABELS[prediction]}",
            (15, 83),
            0.6
        )

        draw_text(
            display,
            f"Confianca: {confidence:.1%}",
            (15, 105),
            0.55
        )

        cv2.rectangle(
            display,
            (350, 92),
            (625, 104),
            (65, 65, 65),
            -1
        )

        cv2.rectangle(
            display,
            (350, 92),
            (350 + int(275 * confidence), 104),
            (0, 200, 0),
            -1
        )

        if (
            last_action
            and now - action_time < 1.2
        ):

            cv2.rectangle(
                display,
                (120, 165),
                (520, 220),
                (20, 20, 20),
                -1
            )

            draw_text(
                display,
                last_action,
                (145, 203),
                1.0,
                (0, 255, 255),
                2
            )

        cv2.rectangle(
            display,
            (0, 395),
            (640, 480),
            (20, 20, 20),
            -1
        )

        draw_text(
            display,
            f"ESQ: {counts['LEFT']} | "
            f"DIR: {counts['RIGHT']} | "
            f"CIMA: {counts['UP']} | "
            f"BAIXO: {counts['DOWN']}",
            (15, 420),
            0.55,
            (0, 255, 0)
        )

        draw_text(
            display,
            "ESPACO: Bloquear/Liberar | R: Resetar",
            (15, 447),
            0.5
        )

        draw_text(
            display,
            "Q: Sair",
            (15, 469),
            0.5
        )

        cv2.imshow(
            "Sonarix - Flick Classifier",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == 32:

            playing = not playing

            buffer.clear()

            state = "WAIT_NEUTRAL"

            neutral_since = None
            candidate = None
            candidate_count = 0

        elif key == ord("r"):

            buffer.clear()

            state = "WAIT_NEUTRAL"

            neutral_since = None
            candidate = None
            candidate_count = 0

            prediction = "OTHER"
            confidence = 0.0

            last_action = ""

            for direction in counts:
                counts[direction] = 0

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
