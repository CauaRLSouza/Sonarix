
import cv2
import mediapipe as mp
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gesture_controller import GestureController


BASE_DIR = Path(__file__).resolve().parent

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

controller = GestureController()

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

buttons = [
    ("BOTAO 1", 30, 100, 190, 180),
    ("BOTAO 2", 240, 100, 400, 180),
    ("BOTAO 3", 450, 100, 610, 180),
    ("BOTAO 4", 135, 280, 295, 360),
    ("BOTAO 5", 345, 280, 505, 360)
]

selected = "Nenhum"
last_timestamp = -1

try:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.resize(frame, (640, 480))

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
            image, timestamp
        )

        display = cv2.flip(frame, 1)

        display = cv2.convertScaleAbs(
            display,
            alpha=0.45,
            beta=0
        )

        gesture = None

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            gesture = controller.update(
                hand, 640, 480
            )

            for point in hand:

                x = 639 - int(point.x * 640)
                y = int(point.y * 480)

                cv2.circle(
                    display,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1
                )

        else:

            controller.reset()

        for name, x1, y1, x2, y2 in buttons:

            hovering = (
                gesture is not None
                and gesture["active"]
                and x1 <= gesture["x"] <= x2
                and y1 <= gesture["y"] <= y2
            )

            if hovering and gesture["click"]:
                selected = name

            if hovering:
                color = (0, 220, 255)

            elif selected == name:
                color = (0, 200, 0)

            else:
                color = (200, 200, 200)

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                display,
                name,
                (x1 + 25, y1 + 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        if gesture and gesture["active"]:

            position = (
                gesture["x"],
                gesture["y"]
            )

            color = (
                (0, 255, 0)
                if gesture["pinching"]
                else (255, 255, 255)
            )

            cv2.circle(
                display,
                position,
                10,
                color,
                2
            )

            cv2.circle(
                display,
                position,
                3,
                color,
                -1
            )

        cv2.putText(
            display,
            "SONARIX - Teste de gestos",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Selecionado: {selected}",
            (20, 440),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Indicador: cursor | Pinca: clique | Q: sair",
            (20, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Sonarix - Gestos",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
