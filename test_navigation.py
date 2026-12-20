
import cv2
import mediapipe as mp
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from navigation_gestures import NavigationGestures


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

navigation = NavigationGestures()

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_timestamp = -1

last_action = ""
action_time = 0

playing = False

labels = {
    "BACK": "VOLTAR",
    "PLAY": "REPRODUZIR",
    "SWIPE_LEFT": "ESQUERDA",
    "SWIPE_RIGHT": "DIREITA",
    "SWIPE_UP": "CIMA",
    "SWIPE_DOWN": "BAIXO"
}

counts = {
    action: 0
    for action in labels
}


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

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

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

        action = navigation.update(
            hand,
            enabled=not playing
        )

        if action:

            last_action = labels[action]

            action_time = time.monotonic()

            counts[action] += 1

            print(
                f"Gesto: {last_action}"
            )

            if action == "PLAY":

                playing = True

                navigation.reset()

        cv2.rectangle(
            display,
            (0, 0),
            (640, 115),
            (20, 20, 20),
            -1
        )

        draw_text(
            display,
            "SONARIX - Navegacao",
            (15, 28),
            0.8,
            thickness=2
        )

        status = (
            "TOCANDO - Gestos bloqueados"
            if playing
            else "MENU - Gestos ativos"
        )

        status_color = (
            (0, 100, 255)
            if playing
            else (0, 255, 0)
        )

        draw_text(
            display,
            status,
            (15, 60),
            0.65,
            status_color,
            2
        )

        draw_text(
            display,
            navigation.debug,
            (15, 95),
            0.55,
            (0, 255, 255)
        )

        if (
            last_action
            and time.monotonic() - action_time < 1.2
        ):

            cv2.rectangle(
                display,
                (120, 165),
                (520, 230),
                (20, 20, 20),
                -1
            )

            draw_text(
                display,
                last_action,
                (145, 207),
                1.0,
                (0, 255, 255),
                2
            )

        cv2.rectangle(
            display,
            (0, 385),
            (640, 480),
            (20, 20, 20),
            -1
        )

        draw_text(
            display,
            f"ESQ: {counts['SWIPE_LEFT']} | "
            f"DIR: {counts['SWIPE_RIGHT']} | "
            f"CIMA: {counts['SWIPE_UP']} | "
            f"BAIXO: {counts['SWIPE_DOWN']}",
            (15, 410),
            0.55,
            (0, 255, 0)
        )

        draw_text(
            display,
            f"VOLTAR: {counts['BACK']} | "
            f"PLAY: {counts['PLAY']}",
            (15, 435),
            0.55,
            (0, 255, 0)
        )

        draw_text(
            display,
            "ESPACO: Play/Pause | R: Resetar | Q: Sair",
            (15, 465),
            0.5
        )

        cv2.imshow(
            "Sonarix - Navegacao",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

        elif key == 32:

            playing = not playing

            navigation.reset()

            print(
                "Tocando" if playing
                else "Pausado"
            )

        elif key == ord("r"):

            navigation.reset()

            playing = False
            last_action = ""

            for action in counts:
                counts[action] = 0

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
