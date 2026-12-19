
import cv2
import mediapipe as mp
import time

from pathlib import Path
from ultralytics import YOLO
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# CONFIGURACOES

BASE_DIR = Path(__file__).resolve().parent

YOLO_PATH = (
    BASE_DIR / "runs" / "sertaneural_v1"
    / "weights" / "best.pt"
)

HAND_MODEL_PATH = (
    BASE_DIR / "models" / "hand_landmarker.task"
)

CONFIDENCE = 0.50
IMAGE_SIZE = 320

SHOW_LANDMARKS = True
SHOW_BOXES = True

CHORD_NAMES = {
    "A": "La maior",
    "B": "Si maior",
    "C": "Do maior",
    "D": "Re maior",
    "E": "Mi maior",
    "F": "Fa maior",
    "G": "Sol maior"
}


# CARREGAR YOLO

print("Carregando YOLO...")

model = YOLO(str(YOLO_PATH))


# CARREGAR MEDIAPIPE

print("Carregando MediaPipe...")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(
    options
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# WEBCAM

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    detector.close()
    raise RuntimeError("Webcam indisponivel.")

last_timestamp = -1
last_time = time.perf_counter()
fps = 0

print("Sertaneural iniciado!")


try:

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        height, width = frame.shape[:2]

        # YOLO recebe a imagem original

        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device="cpu",
            verbose=False
        )[0]

        # MediaPipe recebe a imagem original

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

        hands = detector.detect_for_video(
            image,
            timestamp
        )

        # Espelhar somente a visualizacao

        display = cv2.flip(frame, 1)

        detected_chord = "--"
        best_confidence = 0.0

        # RESULTADOS DO YOLO

        for box in results.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            chord = model.names[class_id]

            if confidence > best_confidence:
                best_confidence = confidence
                detected_chord = chord

            if SHOW_BOXES:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Corrigir coordenadas espelhadas

                x1, x2 = width - 1 - x2, width - 1 - x1

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (255, 200, 0),
                    2
                )

                cv2.putText(
                    display,
                    f"{chord} {confidence:.0%}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 200, 0),
                    2
                )

        # RESULTADOS DO MEDIAPIPE

        for index, hand in enumerate(
            hands.hand_landmarks
        ):

            points = [
                (
                    width - 1 - int(p.x * width),
                    int(p.y * height)
                )
                for p in hand
            ]

            if SHOW_LANDMARKS:

                for start, end in CONNECTIONS:

                    cv2.line(
                        display,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                for point in points:

                    cv2.circle(
                        display,
                        point,
                        3,
                        (0, 0, 255),
                        -1
                    )

                wrist = points[0]

                cv2.putText(
                    display,
                    f"Mao {index + 1}",
                    (wrist[0], wrist[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        # CALCULAR FPS

        now = time.perf_counter()

        elapsed = now - last_time

        last_time = now

        if elapsed > 0:

            current_fps = 1 / elapsed

            fps = (
                fps * 0.9
                + current_fps * 0.1
            )

        # INTERFACE

        overlay = display.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (width, 115),
            (15, 15, 15),
            -1
        )

        display = cv2.addWeighted(
            overlay, 0.8,
            display, 0.2,
            0
        )

        chord_name = CHORD_NAMES.get(
            detected_chord,
            "Nenhum acorde"
        )

        texts = [
            "SERTANEURAL",
            f"Acorde: {detected_chord} - {chord_name}",
            f"Confianca: {best_confidence:.1%}",
            f"Maos: {len(hands.hand_landmarks)} | FPS: {fps:.1f}"
        ]

        for i, text in enumerate(texts):

            cv2.putText(
                display,
                text,
                (15, 23 + i * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

        cv2.putText(
            display,
            "M: Maos | B: Caixas | Q: Sair",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow("Sertaneural", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("m"):
            SHOW_LANDMARKS = not SHOW_LANDMARKS

        elif key == ord("b"):
            SHOW_BOXES = not SHOW_BOXES

finally:

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
